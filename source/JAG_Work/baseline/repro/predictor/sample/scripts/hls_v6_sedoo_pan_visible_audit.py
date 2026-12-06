"""Match the real SEDOO files to exact HLS scenes without reading target bands."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BufferedReader
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile

import hls_v6_sedoo_pan_archive as archive
import hls_v6_sedoo_pan_hls_screen as quality
from hls_v5_products import checksum, credentials, crop
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import hp, index_rows
from hls_v6_pareto_case import write_raster
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_SEDOO_VISIBLE_SOURCE_MATCH.json"
DATA = R6 / "sedoo_pan_visible_provenance"
VISIBLE = (("B02", 2), ("B03", 3))
MIN_CORRELATION = .98
MIN_PIXELS = 500


def archive_crop(row, source, target_grid):
    date, key = row["day"], row["area"]
    stamp = date.replace("-", "")
    code = row["archive_area"]
    index = archive.META / f"{code}_p_index_pan.csv"
    registered = source["metadata"]
    verify_source(index, registered["original_member_sha256"][registered["source_indices"]["p"]])
    advertised = index_rows(index.read_bytes())[date]
    suffixes = {"pan": f"/landsat_pan_{stamp}.tif", "pan_mask": f"/landsat_pan_mask_{stamp}.tif",
                "landsat": f"/landsat_bands_{stamp}.tif", "landsat_mask": f"/landsat_mask_{stamp}.tif"}
    receipt, values, grids = {}, {}, {}
    with archive.open_archive(source["url"]) as ranges, ZipFile(BufferedReader(ranges)) as original:
        for label, suffix in suffixes.items():
            item = next(m for m in original.infolist() if m.filename.endswith(suffix))
            data = original.read(item)
            receipt[label] = {"member": item.filename, "crc32": f"{item.CRC:08x}", "sha256": sha256(data).hexdigest(),
                              "bytes": len(data)}
            if label in ("pan", "pan_mask"):
                path = DATA / f"{key}_{date}_{label}_original.tif"
                path.write_bytes(data)
                receipt[label]["preserved_file"] = path.relative_to(ROOT).as_posix()
            with MemoryFile(data) as raw, raw.open() as image:
                grids[label] = (image.shape, image.transform, image.crs)
                if label == "landsat":
                    # Access the exact two visible source bands, without opening the held red or NIR bands.
                    values[label] = image.read([index for _, index in VISIBLE], masked=True).astype(float).filled(np.nan)
                else:
                    values[label] = image.read(1)
    if (grids["pan"] != grids["pan_mask"] or grids["landsat"] != grids["landsat_mask"]
            or grids["pan"][0] != (660, 660) or grids["pan"][1].a != 15. or grids["landsat"][1].a != 30.):
        raise ValueError("Observed archive files lie on inconsistent 15/30 m grids")
    clear = values["pan_mask"] == 0
    if abs(clear.mean() - float(advertised["clear_pixel_rate"])) > 1e-5:
        raise ValueError("The actual PAN mask disagrees with the archived date index")
    valid = values["landsat_mask"] == 0
    normalized = np.where(valid[np.newaxis], values["landsat"]*.0001, np.nan)
    aligned = np.stack([remap(v, *grids["landsat"][1:], *target_grid, Resampling.average) for v in normalized])
    data_file = DATA / f"{key}_{date}_archive_visible_30m.tif"
    rasters = write_raster(data_file, target_grid, np.where(np.isfinite(aligned), aligned, -9999.),
                           ("Archived Landsat blue reflectance", "Archived Landsat green reflectance"))
    return aligned, {"archive": source["archive"], "url": source["url"], "pan_valid_fraction": float(clear.mean()),
                     "bytes_transferred_from_archive": ranges.bytes_read, "original_member_receipts": receipt,
                     "source_range_sha256": ranges.receipts, "matching_visible_crop": rasters}


def inspect(row, source, hls, auth):
    key, day, center = row["area"], row["day"], source["metadata"]["center"]
    masks = {s["band"]: s for s in row["layers"] if s["side"] == "l"}
    cloud = masks["Fmask"]
    verify_source(ROOT / cloud["path"], cloud["sha256"])
    with rasterio.open(ROOT / cloud["path"]) as frame:
        target_grid = frame.shape, frame.transform, frame.crs
        cloudy = frame.read(1).astype(np.uint16) & 63 != 0
    supplies = [crop(key, day, "l", band, hls, auth, destination=DATA, center=center, path_root=ROOT)
                for band, _ in VISIBLE]
    if not all(x["status"] == "ok" for x in supplies):
        raise ValueError("The same dated HLS visible bands could not be read")
    visible = []
    for src in supplies:
        verify_source(ROOT / src["path"], src["sha256"])
        with rasterio.open(ROOT / src["path"]) as file:
            if (file.shape, file.transform) != target_grid[:2]:
                raise ValueError("The visible band uses another assessment footprint")
            visible.append(file.read(1, masked=True).astype(float).filled(np.nan)*.0001)
    aligned, own = archive_crop(row, source, target_grid)
    comparisons = {}
    for (name, _), published, archived in zip(VISIBLE, visible, aligned, strict=True):
        common = ~cloudy & np.isfinite(published+archived) & (published > 0.) & (archived > 0.)
        if common.sum() < MIN_PIXELS:
            comparisons[name] = {"n_common_pixels": int(common.sum()), "passed": False}
            continue
        left, right = [hp(np.where(common, a, np.nan)) for a in (published, archived)]
        texture = np.isfinite(left+right)
        rho = float(np.corrcoef(published[common], archived[common])[0, 1])
        detailed = float(np.corrcoef(left[texture], right[texture])[0, 1]) if texture.sum() >= MIN_PIXELS else np.nan
        comparisons[name] = {"n_common_pixels": int(common.sum()), "correlation": rho if np.isfinite(rho) else None,
                             "n_common_highpass_pixels": int(texture.sum()),
                             "independent_highpass_correlation": detailed if np.isfinite(detailed) else None,
                             "passed": bool(np.isfinite(rho) and rho >= MIN_CORRELATION)}
    aligned = all(v["passed"] for v in comparisons.values())
    print(key, day, aligned, {name: item.get("correlation") for name, item in comparisons.items()}, flush=True)
    return {"area": key, "day": day, "hls_l30": row["landsat"], "hls_level1_tag": row["landsat_level1_scene"],
            "published_source_tracking": own, "hls_ancillary": cloud, "hls_visible_bands": supplies,
            "actual_same_day_cross_source_visible_match": aligned, "bands": comparisons}


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    census = json.loads(quality.OUT.read_bytes())
    sources = {r["archive"]: r for r in json.loads(archive.OUT.read_bytes())["source_archives"]}
    fixed = [r for r in census["records"] if r["ancillary_qualification"].get("possible_held_quadrants", 0) > 0]
    areas = sorted(census["summary"], key=lambda a: (-census["summary"][a]["dates_passing_necessary_masks_and_angles"], a))[:2]
    picked = [min((r for r in fixed if r["area"] == a),
                  key=lambda r: (-r["ancillary_qualification"]["joint_clear_angle_area_fraction"], r["day"])) for a in areas]
    catalogue = {}
    for path, digest in census["source_metadata_sha256"].items():
        verify_source(ROOT / path, digest)
        catalogue.update((r["id"], r) for r in json.loads((ROOT / path).read_bytes())["records"])
    auth = credentials([(r["day"], r["nominated_gap_minutes"], catalogue[r["landsat"]], catalogue[r["sentinel"]]) for r in picked])
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(inspect, row, sources[row["source_archive"]], catalogue[row["landsat"]], auth) for row in picked]
        result = [d.result() for d in jobs]
    write_json(OUT, {"scope": "non-target blue and green registration and archive-source corroboration for two blind quality examples",
                     "quality_manifest_sha256": checksum(quality.OUT), "archive_manifest_sha256": checksum(archive.OUT),
                     "independent_scene_production_ids_in_sedoo_archive": False, "target_red_and_nir_values_decoded": 0,
                     "minimum_common_pixels": MIN_PIXELS, "minimum_correlation_by_visible_band": MIN_CORRELATION,
                     "script_sha256": checksum(Path(__file__)), "actual_examples": result})


if __name__ == "__main__":
    run()
