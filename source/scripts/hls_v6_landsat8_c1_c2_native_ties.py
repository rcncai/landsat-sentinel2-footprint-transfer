"""Verify historical Landsat 8 PAN against the same acquisition at native C2 support."""

from concurrent.futures import ThreadPoolExecutor
import json
from math import radians, sin
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
import requests
from shapely.geometry import shape

import hls_v6_area_native_mosaic_source_audit as official
import hls_v6_landsat8_c1_pan_provenance as earlier
import hls_v6_landsat8_c1_quality_geometry as screen
from hls_v5_products import checksum, crop
from hls_v6_area_swir_geometry_weights import moved
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import fit_shift, hp
from hls_v6_pareto_case import asset
from hls_v6_spatial_response import remap


OUT = RESULTS / "PAN_AREA_LANDSAT8_C1_C2_NATIVE_TIES.json"
DATA = R6 / "landsat8_c1_c2_native_ties"
BANDS = ("blue", "green", "qa_pixel")


def assets_token(item):
    found = {}
    for field in BANDS:
        uri = urlsplit(item["assets"][field]["href"])
        bank = uri.netloc.split(".")[0], uri.path.split("/")[1]
        if bank in found:
            continue
        with requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{bank[0]}/{bank[1]}", timeout=(8, 18)) as response:
            response.raise_for_status()
            found[bank] = response.json()["token"]
    return found


def align_blind(row, center):
    candidate = row["collection1_candidates"][0]
    c2level1 = candidate["original_acquisition_collection2"]
    item, catalogue = official.original_footprint(c2level1)
    latlon, mask = official.visible_grid(row)
    if not shape(item["geometry"]).covers(latlon):
        raise ValueError("The exact Collection 2 Landsat scene lacks full native footprint coverage")
    meta, mtl = earlier.mtl(row, candidate)
    old_time = pd.Timestamp(row["day"] + "T" + meta["SCENE_CENTER_TIME"])
    official_time = pd.Timestamp(item["properties"]["datetime"])
    seconds = abs((old_time - official_time).total_seconds())
    if seconds > 2.:
        raise ValueError("Collection 1 and Collection 2 refer to different Landsat sensing times")
    raw, _, pan = earlier.native_crop(candidate, "B8.TIF", center)
    if np.count_nonzero(raw) < earlier.MIN_PIXELS:
        raise ValueError("The actual C1 PAN band lacks valid coverage")
    auth = assets_token(item)
    visible = [crop(row["area"], row["day"], "l", band, item, auth, destination=DATA,
                    center=center, path_root=ROOT, window_size=160) for band in BANDS]
    tags, target = asset(visible, "l", "qa_pixel")
    clear = np.isfinite(tags) & ((np.nan_to_num(tags, nan=255.).astype(np.uint16) & 191) == 0)
    native, raw_receipts = {}, {"B8": pan}
    for k, band in ((2, "blue"), (3, "green")):
        c1, grid, raw_receipts[f"B{k}"] = earlier.native_crop(candidate, f"B{k}.TIF", center)
        positive = (c1 > 0.)
        solar = sin(radians(float(meta["SUN_ELEVATION"])))
        corrected = np.where(positive, (c1 * float(meta[f"REFLECTANCE_MULT_BAND_{k}"])
                                     + float(meta[f"REFLECTANCE_ADD_BAND_{k}"])) / solar, np.nan)
        onto_wrs = remap(corrected, *grid[1:], *target, Resampling.bilinear)
        truth, frame = asset(visible, "l", band)
        if frame != target:
            raise ValueError("An accepted C2 reference band uses a different WRS lattice")
        specification = item["assets"][band]["raster:bands"][0]
        observed = truth * specification["scale"] + specification["offset"]
        support = clear & np.isfinite(onto_wrs + observed) & (onto_wrs > 0.) & (observed > 0.)
        native[band] = (hp(np.where(support, observed, np.nan)), hp(np.where(support, onto_wrs, np.nan)))
    rr, cc = np.indices(target[0])
    interior = (rr >= 5) & (cc >= 5) & (rr < target[0][0] - 5) & (cc < target[0][1] - 5)
    comparisons = []
    for half in (0, 1):
        held = (rr >= target[0][0] // 2) == half
        offset, before, fit = fit_shift(*native["blue"], interior & ~held)
        offset_m = offset * abs(target[1].a)
        truth, unregistered = native["green"]
        registered = moved(unregistered, offset_m, target)
        good = held & interior & np.isfinite(truth + unregistered + registered)
        if good.sum() < earlier.MIN_PIXELS:
            raise ValueError("The independent native C2 green comparison has too few common observations")
        scores = [float(np.corrcoef(truth[good], raw[good])[0, 1]) for raw in (unregistered, registered)]
        comparisons.append({"held_half_index": half, "shift_c1_to_c2_row_col_metres": offset_m.tolist(),
                            "blue_calibration_highpass_correlation": [before, fit],
                            "independent_green_highpass_before_after": scores, "independent_green_n": int(good.sum())})
    coherence = float(np.linalg.norm(np.subtract(*(d["shift_c1_to_c2_row_col_metres"] for d in comparisons))))
    return {"area": row["area"], "day": row["day"], "status": "actual_independent_native_blue_green_test",
            "level1_id_in_hls_source_header": c2level1, "native_c2_l2_id": item["id"],
            "same_acquisition_sensor_time_difference_seconds": seconds,
            "c2_catalogue": {"path": catalogue.relative_to(ROOT).as_posix(), "sha256": checksum(catalogue)},
            "original_c1_mtl": mtl, "original_c1_rasters": raw_receipts, "original_c2_rasters": visible,
            "quality_window": mask, "north_south_fitted_shift_disagreement_m": coherence,
            "native_c2_30m_grid": {"transform": list(target[1])[:6], "crs": target[2].to_wkt()},
            "opposite_half_spectral_cross_checks": comparisons}


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    quality = json.loads(screen.OUT.read_bytes())
    high_support = {a for a, r in quality["areas"].items() if r["dates_passing_necessary_masks_and_angles"] >= 5}
    work = sorted((r for r in quality["records"] if r["area"] in high_support and r["ancillary_qualification"].get("possible_held_quadrants", 0) > 0),
                  key=lambda r: (r["area"], r["day"]))
    DATA.mkdir(exist_ok=True)

    def audit(row):
        try:
            report = align_blind(row, quality["centers"][row["area"]])
            print(row["area"], row["day"], [r["independent_green_highpass_before_after"] for r in report["opposite_half_spectral_cross_checks"]], flush=True)
            return report
        except (requests.RequestException, OSError, rasterio.errors.RasterioError, KeyError, ValueError) as failure:
            failure_label = str(failure)[:180] if type(failure) is ValueError else type(failure).__name__
            print(row["area"], row["day"], failure_label, flush=True)
            return {"area": row["area"], "day": row["day"], "status": "native_cross_source_not_proven", "reason": failure_label}

    with patch.object(official, "STAC_RECORDS", DATA), ThreadPoolExecutor(max_workers=4) as pool:
        dates = list(pool.map(audit, work))
    counts = {a: sum(x["status"] == "actual_independent_native_blue_green_test" for x in dates if x["area"] == a) for a in sorted(high_support)}
    write_json(OUT, {"scope": "blind C1 PAN and original same-acquisition C2 visible geometry, no target reflectance opened",
                     "blind_quality_sha256": checksum(screen.OUT), "script_sha256": checksum(Path(__file__)),
                     "target_red_nir_values_decoded": 0, "actual_source_counts": counts, "dates": dates})
    print(counts, flush=True)


if __name__ == "__main__":
    run()
