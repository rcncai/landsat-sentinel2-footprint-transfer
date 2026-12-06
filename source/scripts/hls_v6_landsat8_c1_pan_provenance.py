"""Read official Landsat 8 C1 Band 8 and test the C1–C2 geometry with other bands."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import radians, sin
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
import requests

import hls_v6_landsat8_collection1_source as sources
from hls_v5_products import checksum, credentials, crop
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import fit_shift, hp
from hls_v6_pareto_case import asset
from hls_v6_sedoo_pan_visible_audit import MIN_CORRELATION, MIN_PIXELS
from hls_v6_spatial_response import remap
from hls_v6_area_swir_geometry_weights import moved
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_LANDSAT8_C1_REAL_BAND8_AND_C2_PROVENANCE.json"
DATA = R6 / "landsat8_c1_pan_provenance"
LAYER_NAMES = ("B8.TIF", "B2.TIF", "B3.TIF")


def mtl(row, source):
    name = source["official_collection1_tier1"]
    url = source["google_objects"]["MTL.txt"]
    filename = DATA / f"{name}_MTL.txt"
    with requests.get(url, timeout=(10, 24)) as res:
        res.raise_for_status()
        raw = res.content
    values = {}
    for line in raw.decode("ascii").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip().strip('"')
    c2 = source["original_acquisition_collection2"]
    if (values["LANDSAT_PRODUCT_ID"] != name or values["DATE_ACQUIRED"] != row["day"]
            or values["SPACECRAFT_ID"] != "LANDSAT_8" or values["COLLECTION_NUMBER"] != "01"
            or values["COLLECTION_CATEGORY"] != "T1"
            or "".join(f"{int(values[k]):03d}" for k in ("WRS_PATH", "WRS_ROW")) != c2.split("_")[2]):
        raise ValueError("The official C1 MTL does not match the HLS Collection 2 acquisition")
    filename.write_bytes(raw)
    return values, {"path": filename.relative_to(ROOT).as_posix(), "url": url, "sha256": checksum(filename), "bytes": len(raw)}


def native_crop(source, suffix, center):
    name = source["official_collection1_tier1"]
    url = source["google_objects"][suffix]
    with requests.get(url, headers={"Range": "bytes=0-4095"}, stream=True, timeout=(8, 18)) as response:
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-4095/"):
            raise ValueError("The public archived TIFF did not honor the byte-range request")
        source_bytes = int(response.headers["Content-Range"].split("/")[1])
        header = response.raw.read(4096)
        if len(header) != 4096 or header[:4] not in (b"II*\x00", b"MM\x00*"):
            raise ValueError("Archived byte-range header is not Classic TIFF")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="28", GDAL_HTTP_CONNECTTIMEOUT="8",
                      GDAL_HTTP_MAX_RETRY="1", GDAL_HTTP_MULTIRANGE="SERIAL", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF"):
        with rasterio.open(url) as original:
            expected = 15. if suffix == "B8.TIF" else 30.
            if original.res != (expected, expected) or original.count != 1 or original.dtypes[0] != "uint16":
                raise ValueError("The Landsat native product resolution or datatype is inconsistent")
            xy = Transformer.from_crs(4326, original.crs, always_xy=True).transform(*center)
            i, j = original.index(*xy)
            half = int(3240 / expected)
            win = Window(j - half, i - half, half * 2, half * 2)
            if j - half < 0 or i - half < 0 or j + half > original.width or i + half > original.height:
                raise ValueError("The original Landsat footprint does not contain the full registered window")
            raw = original.read(1, window=win)
            edge = original.window_transform(win)
            frame = (raw.shape, edge, original.crs)
            file = DATA / f"{name}_{suffix}"
            with rasterio.open(file,"w",driver="GTiff",count=1,width=raw.shape[1],height=raw.shape[0],dtype=raw.dtype,
                               crs=original.crs,transform=edge,nodata=0,compress="deflate") as output:
                output.write(raw,1)
            full = {"original_shape": original.shape, "original_grid_affine": list(original.transform)[:6],
                    "native_resolution_m": expected, "window": list(win.flatten()), "original_total_bytes": source_bytes,
                    "path": file.relative_to(ROOT).as_posix(), "sha256": checksum(file), "url": url,
                    "first_4096_source_bytes_sha256": sha256(header).hexdigest(), "valid_raw_dn": int(np.count_nonzero(raw))}
    return raw, frame, full


def compare(row, catalog, tokens, center):
    source = row["collection1_candidates"][0]
    metadata, identity = mtl(row, source)
    pan, _, pan_receipt = native_crop(source, LAYER_NAMES[0], center)
    if np.count_nonzero(pan) < MIN_PIXELS:
        raise ValueError("The PAN read contains insufficient real observations")
    georef = {"original_band8_dn": pan_receipt}
    flags, shape = asset(row["layers"], "l", "Fmask")
    haze = (~np.isfinite(flags)) | ((np.nan_to_num(flags, nan=255.).astype(np.uint16) & 63) != 0)
    pairs, visible = {}, []
    for band in ("B02", "B03"):
        number = int(band[-1])
        raw, frame, receipt = native_crop(source, f"B{number}.TIF", center)
        scale = float(metadata[f"REFLECTANCE_MULT_BAND_{number}"])
        offset = float(metadata[f"REFLECTANCE_ADD_BAND_{number}"])
        toa = np.where(raw > 0., (raw * scale + offset) / sin(radians(float(metadata["SUN_ELEVATION"]))), np.nan)
        archived = remap(toa, *frame[1:], *shape, Resampling.cubic)
        hls = crop(row["area"], row["day"], "l", band, catalog[row["landsat"]], tokens, destination=DATA,
                   center=center, path_root=ROOT, window_size=shape[0][0])
        reference, hls_frame = asset([hls], "l", band)
        if hls_frame != shape:
            raise ValueError("The non-target C2 optical check changed the HLS grid")
        valid = (~haze) & (reference > 0.) & (archived > 0.)
        old, new = (hp(np.where(valid, v, np.nan)) for v in (reference * .0001, archived))
        support = valid & np.isfinite(new + old)
        rho = float(np.corrcoef(reference[valid], archived[valid])[0, 1])
        pairs[band] = (old, new, support, rho)
        visible.append(hls)
        georef[f"original_{band}_dn"] = receipt
    y, x = np.indices(shape[0])
    inner = (y >= 6) & (x >= 6) & (y < shape[0][0] - 6) & (x < shape[0][1] - 6)
    sections = []
    for q in (0, 1):
        half = (y >= shape[0][0] // 2) == q
        bl_c2, bl_c1, _, _ = pairs["B02"]
        shift, raw_score, estimate = fit_shift(bl_c2, bl_c1, inner & half)
        ref, original, base, _ = pairs["B03"]
        shift_m = shift * 30.
        shifted = moved(original, shift_m, shape)
        target = inner & (~half) & base & np.isfinite(shifted)
        if target.sum() < MIN_PIXELS:
            raise ValueError("Independent green band lacks common cross-half support")
        corr = [float(np.corrcoef(ref[target], v[target])[0, 1]) for v in (original, shifted)]
        sections.append({"training_half": q, "c1_to_hls_translation_row_col_m": shift_m.tolist(),
                         "trained_blue_highpass_correlation": [raw_score, estimate],
                         "held_green_highpass_correlation": corr, "n_held_green": int(target.sum())})
    correlations = {k: {"common_pixel_correlation": rho, "n_highpass_common": int(support.sum()),
                         "same_day_source_matches": bool(rho >= MIN_CORRELATION and support.sum() >= MIN_PIXELS)}
                    for k, (_, _, support, rho) in pairs.items()}
    return {"area": row["area"], "day": row["day"], "source": source, "hls_l30_id": row["landsat"],
            "official_c1_metadata": identity, "c1_solar_elevation": float(metadata["SUN_ELEVATION"]),
            "absolute_time_of_acquisition_utc_c1": metadata["SCENE_CENTER_TIME"],
            "rasters": georef, "visible_hls_sources": visible, "visible_source_provenance": correlations,
            "cross_half_blue_to_independent_green": sections}


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    panel = json.loads(sources.FIRST.read_bytes())
    candidates = {a: sorted((r for r in panel["records"] if r["area"] == a
                    and r["ancillary_qualification"].get("possible_held_quadrants", 0) > 0),
                    key=lambda r: (-r["ancillary_qualification"]["joint_clear_angle_area_fraction"], r["day"])) for a in panel["centers"]}
    ordered = sorted((a for a in candidates if candidates[a]), key=lambda a: (-len(candidates[a]), -candidates[a][0]["ancillary_qualification"]["joint_clear_angle_area_fraction"], a))
    selected = [candidates[a][0] for a in ordered[:2]]
    catalog = {}
    for filename, digest in panel["source_metadata_sha256"].items():
        if any(filename.endswith(f"_{r['area']}.json") and r["day"][:4] in filename for r in selected):
            verify_source(ROOT / filename, digest)
            catalog.update((r["id"], r) for r in json.loads((ROOT / filename).read_bytes())["records"])
    auth = credentials([(r["day"], r["nominated_gap_minutes"], catalog[r["landsat"]], catalog[r["sentinel"]]) for r in selected])
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        todo = [pool.submit(compare, row, catalog, auth, panel["centers"][row["area"]]) for row in selected]
        evidence = [job.result() for job in todo]
    receipt = {"scope": "real 15 m C1 Band 8 and separate C2 source verification only; no HLS target spectra opened",
               "source_quality_sha256": checksum(sources.FIRST), "script_sha256": checksum(Path(__file__)),
               "run_utc": datetime.now(timezone.utc).isoformat(), "target_red_nir_values_decoded": 0, "actual_scenes": evidence}
    write_json(OUT, receipt)
    for r in evidence:
        print(r["area"], r["day"], r["visible_source_provenance"], r["cross_half_blue_to_independent_green"], flush=True)


if __name__ == "__main__":
    run()
