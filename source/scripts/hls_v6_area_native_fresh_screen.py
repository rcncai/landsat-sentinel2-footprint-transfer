"""Qualify new HLS regions from independent locations, instrument metadata, and quality rasters."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from unittest.mock import patch

from affine import Affine
import numpy as np
import rasterio
from rasterio.windows import Window

import hls_v6_area_2026_geometry_qualification as year_qualification
import hls_v6_area_pan_panel as history
import hls_v6_area_temporal_coverage as landsat
import hls_v6_blend_future_panel as survey
import hls_v6_external_geometry_screen as angles
from hls_v6_external_geometry_recovery import same_projected_mapping, save_like, solar_zenith_utc
import hls_v6_prospective_quality as quality
from hls_v5_products import checksum, credentials, crop
from hls_v6_inputs import CANDIDATES, R6, RESULTS, ROOT, get_catalogue, write_json
from scientific_replay import verify_source


CENTERS = {"yazoo_mississippi_delta": (-90.55, 33.43), "haryana_karnal_plain": (76.87, 29.67),
           "wimmera_wheatbelt": (142.09, -36.48), "pergamino_pampas": (-60.59, -33.87)}
YEARS = (2022, 2023, 2024, 2025, 2026)
ANGLE_SOURCE = RESULTS / "PAN_AREA_NATIVE_FRESH_HLS_ANGLES.json"
OUT = RESULTS / "PAN_AREA_NATIVE_FRESH_HLS_QUALIFICATION.json"
DATA = R6 / "pan_area_native_fresh_ancillary"
FIRST = RESULTS / "PAN_AREA_NATIVE_FRESH_HLS_QUALIFICATION_FIRST_PASS.json"


def historical_centers():
    points = history.known_centers() | {name: spec[0] for name, spec in CANDIDATES.items()}
    records = (*RESULTS.glob("*FREEZE.json"), *RESULTS.glob("*PLAN.json"), *RESULTS.glob("*REGISTRATION.json"))
    sources = {}
    for path in sorted(records):
        document = json.loads(path.read_bytes())
        centers = document.get("centers", {})
        if isinstance(centers, dict) and centers:
            points.update({key: row for key, row in centers.items()
                           if isinstance(row, (list, tuple)) and len(row) == 2})
            sources[path.relative_to(ROOT).as_posix()] = checksum(path)
    return points, sources


def separation():
    points, sources = historical_centers()
    nearest = {key: min((history.established.GEODESIC.inv(*center, *other)[2]/1000, label)
                       for label, other in points.items()) for key, center in CENTERS.items()}
    if min(distance for distance, _ in nearest.values()) < 150:
        raise ValueError(f"A nominated center is too close to an earlier experiment: {nearest}")
    return nearest, sources


def retrieve(region, year):
    branch = f"band_blend_{year}"
    window = (f"{year}-01-01", f"{year}-12-31")
    catalog = get_catalogue(region, region=(CENTERS[region], window), branch=branch)
    return region, (catalog, R6/f"stac_{branch}_{region}.json")


def inspect(region, scenario, l30, s30, tokens):
    source = landsat.stable_source(region, scenario, l30, tokens)
    candidates = source["level1_candidates"]
    if candidates:
        exact = candidates[0]["level1_scene"]
        if exact.startswith(("LC08_L1TP_", "LC09_L1TP_")) and exact.endswith("_02_T1"):
            report = quality.collect((scenario | {"landsat_level1_scene": exact}, l30, s30), tokens)
            return report | {"exact_source_header": source}
    return scenario | {"exact_source_header": source, "layers": [],
                       "ancillary_qualification": {"status": "no_exact_terrain_corrected_tier1"}}


def masked_grid_crop(area, day, side, name, item, tokens, *, destination, center, path_root, window_size=160):
    ordinary = crop(area, day, side, name, item, tokens, destination=destination, center=center,
                    path_root=path_root, window_size=window_size)
    correctable = ("SZA", "VZA", "SAA", "VAA")
    stem = f"{area}_{day}_{side}"
    ref = destination / f"{stem}_Fmask.tif"
    if ordinary["status"] == "ok" or center[1] >= 0 or side != "l" or name not in correctable or not ref.exists():
        return ordinary
    source = urlsplit(ordinary["source"])
    token = tokens[source.netloc.split(".")[0], source.path.split("/")[1]]
    output = destination / f"{stem}_{name}.tif"
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="23", GDAL_HTTP_CONNECTTIMEOUT="8",
                          GDAL_HTTP_MULTIRANGE="SERIAL", GDAL_HTTP_MAX_RETRY="1"):
            with rasterio.open(ref) as mask, rasterio.open(f"{ordinary['source']}?{token}") as angle:
                if (angle.res != (30.,30.) or angle.shape != (3660,3660)
                        or not same_projected_mapping(angle.crs.to_wkt(), mask.crs.to_wkt())):
                    raise ValueError("The angle tag does not share the mathematical projection of the actual L30 mask")
                target = mask.transform
                candidates = []
                for offset in (0, -10_000_000, 10_000_000):
                    shifted = Affine.translation(0, offset)*angle.transform
                    col, row = (~shifted)*(target.c, target.f)
                    rounded = round(col), round(row)
                    if (shifted*Affine.translation(*rounded)).almost_equals(target, precision=1e-7):
                        if (0 <= rounded[0] <= angle.width-mask.width and 0 <= rounded[1] <= angle.height-mask.height):
                            candidates.append((offset, Window(*rounded, mask.width, mask.height)))
                if len(candidates) != 1:
                    raise ValueError("A unique native angle window on the existing mask grid could not be proved")
                offset, window = candidates[0]
                values = angle.read(1, window=window)
                if values.shape != mask.shape:
                    raise ValueError("The true angle-pixel window changes receiver dimensions")
                astronomy = {}
                if name == "SZA":
                    visible = values[(values != angle.nodata) & (values >= 0) & (values <= 9000)]
                    if visible.size:
                        measured, expected = float(np.median(visible)*.01), solar_zenith_utc(item, center)
                        if abs(measured-expected) > 2.5:
                            raise ValueError("The recovered solar angle contradicts the independently calculated sun angle")
                        astronomy = {"median_zenith_degrees": measured, "astronomical_zenith_degrees": expected}
                profile = {"driver": "GTiff", "count": 1, "width": mask.width, "height": mask.height, "crs": mask.crs,
                           "transform": target, "nodata": angle.nodata, "dtype": values.dtype, "compress": "deflate"}
                save_like(output, values, profile)
                original_affine = list(angle.transform)[:6]
        with rasterio.open(output) as held:
            np.testing.assert_array_equal(held.read(1), values)
        return {"side": side, "band": name, "status": "ok", "source": ordinary["source"],
                "path": output.relative_to(path_root).as_posix(), "sha256": checksum(output), "bytes": output.stat().st_size,
                "raw_angle_transform": original_affine, "window": list(window.flatten()), "northing_correction_m": offset,
                "fixed_grid_mask_sha256": checksum(ref)} | astronomy
    except (OSError, ValueError, KeyError, rasterio.errors.RasterioError) as error:
        return ordinary | {"geometry_recovery_status": type(error).__name__}


def qualify():
    if OUT.exists():
        raise FileExistsError(OUT)
    nearest, opened = separation()
    print(nearest, flush=True)
    if not ANGLE_SOURCE.exists():
        with patch.multiple(survey, AREAS=CENTERS, YEARS=YEARS, OUT=ANGLE_SOURCE, retrieve=retrieve):
            with patch.object(angles, "MAX_DATES", 48):
                survey.run()
    scene_inventory = json.loads(ANGLE_SOURCE.read_bytes())
    catalogue = {}
    for name, expected in scene_inventory["hls_sources"].items():
        source = ROOT/name
        verify_source(source, expected)
        catalogue.update((r["id"], r) for r in json.loads(source.read_bytes())["records"])
    scenes = [(area, r, catalogue[r["landsat"]], catalogue[r["sentinel"]])
              for area, rows in scene_inventory["qualified_without_pan_pixels"].items() for r in rows]
    tokens = credentials([(r["day"], r["nominated_gap_minutes"], l, s) for _, r, l, s in scenes])
    DATA.mkdir(parents=True, exist_ok=True)
    with patch.object(quality, "DATA", DATA), patch.object(year_qualification, "AREAS", CENTERS):
        with ThreadPoolExecutor(max_workers=10) as pool:
            jobs = [pool.submit(inspect, *scene, tokens) for scene in scenes]
            records = [job.result() for job in jobs]
        summary = quality.summarize(records)
    for area, values in summary.items():
        print(area, values["dates_passing_necessary_masks_and_angles"], flush=True)
    write_json(OUT, {"scope": "candidate-independent sites; quality and source headers only", "centers": CENTERS,
                     "nearest_to_any_old_frozen_site_km": nearest, "previous_registration_sha256": opened,
                     "angle_inventory_sha256": checksum(ANGLE_SOURCE), "source_metadata_sha256": scene_inventory["hls_sources"],
                     "pan_pixels_opened": 0, "target_reflectance_pixels_opened": 0, "summary": summary, "records": records})


def recover():
    previous = json.loads(OUT.read_bytes())
    missing = [r for r in previous["records"] if r["ancillary_qualification"]["status"] == "missing_ancillary"]
    if not missing or FIRST.exists():
        raise ValueError("The unmodified first-pass record must exist with unread native angles")
    catalogue = {}
    for name, expected in previous["source_metadata_sha256"].items():
        verify_source(ROOT/name, expected)
        catalogue.update((r["id"], r) for r in json.loads((ROOT/name).read_bytes())["records"])
    auth = credentials([(r["day"], 0, catalogue[r["landsat"]], catalogue[r["sentinel"]]) for r in missing])

    def fields(row):
        area, day = row["area"], row["day"]
        layers = [a if a["status"] == "ok" else masked_grid_crop(area, day, a["side"], a["band"],
                  catalogue[row["landsat"]], auth, destination=DATA, center=CENTERS[area], path_root=ROOT) for a in row["layers"]]
        row = row | {"layers": layers}
        return row | {"ancillary_qualification": quality.evaluate_record(row)}

    with ThreadPoolExecutor(max_workers=10) as pool:
        fixed = {(r["area"],r["day"]): r for r in pool.map(fields, missing)}
    rows = [fixed.get((r["area"], r["day"]), r) for r in previous["records"]]
    with patch.object(year_qualification, "AREAS", CENTERS):
        summary = quality.summarize(rows)
    FIRST.write_bytes(OUT.read_bytes())
    write_json(OUT, previous | {"records": rows, "summary": summary, "first_pass_sha256": checksum(FIRST),
                               "recovered_header_dates": [list(k) for k, r in fixed.items() if r["ancillary_qualification"]["status"]=="ok"]})
    print({k: v["dates_passing_necessary_masks_and_angles"] for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", action="store_true")
    (recover if parser.parse_args().recover else qualify)()
