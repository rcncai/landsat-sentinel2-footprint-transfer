"""Compare real 15 m PAN offsets with spatially matched 30 m alternatives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.parse import urlsplit
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.enums import Resampling
import requests
from scipy import ndimage

import hls_v6_area_external as historical
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_blend_external as route
import hls_v6_joint_sampling as native
import hls_v6_paired_native_statistics as paired
import hls_v6_pareto_statistics as rules
from hls_v5_products import checksum, crop
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_overlap_transfer import thin
from hls_v6_pan_registration_probe import fit_shift, hp, open_raster
from hls_v6_pareto_case import NIRV_STATISTIC, asset, metrics
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


DATA = R6 / "pan_area_native_30m_comparison"
INPUTS = RESULTS / "PAN_AREA_NATIVE_MULTISPECTRAL_GEOMETRY_INPUTS.json"
OUT = RESULTS / "PAN_AREA_NATIVE_MULTISPECTRAL_GEOMETRY.json"
BANDS = ("green", "red", "qa_pixel")
PAN, DEGRADED, MULTI, ZERO = ("original_15m_pan", "same_pan_at_30m", "native_30m_green_red", "zero_displacement")
ALTERNATIVES = (PAN, DEGRADED, MULTI, ZERO)


def cases():
    with historical.alternate_paths():
        frozen, inputs, geometry = route.cases()
    result = json.loads(historical.OUT.read_bytes())
    verify_source(historical.LOCK, result["freeze_sha256"])
    valid = [r for r in result["all_frozen_dates"] if r["overlap_folds"]]
    return frozen, inputs, geometry, valid


def collect(frozen, inputs, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    collection = {}
    for row in rows:
        a, d = row["area"], row["day"]
        catalogue = historical.EXT / "spatial" / f"{a}_{d}_landsat_stac.json"
        item = json.loads(catalogue.read_bytes())
        native_scene = inputs[row["site"], d]["wrs"]
        if item["id"] != native_scene["landsat_c2"] or item["id"].split("_")[-1] != "T1":
            raise ValueError("The native RGB comparator must use the original T1 Landsat acquisition")
        collection[a, d] = catalogue, item
    auth = {}
    for _, item in collection.values():
        for band in BANDS:
            href = urlsplit(item["assets"][band]["href"])
            key = href.netloc.split(".")[0], href.path.split("/")[1]
            if key not in auth:
                with requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{key[0]}/{key[1]}",
                                  timeout=(8, 16)) as response:
                    response.raise_for_status()
                    auth[key] = response.json()["token"]

    def download(key_and_value):
        (a, d), (p, item) = key_and_value
        layers = [crop(a, d, "l", band, item, auth, destination=DATA, center=frozen["centers"][a],
                       path_root=ROOT, window_size=180) for band in BANDS]
        print(a, d, sum(r["status"] == "ok" for r in layers), flush=True)
        return {"area": a, "day": d, "stac": p.relative_to(ROOT).as_posix(), "stac_sha256": checksum(p), "layers": layers}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(download, collection.items()))
    write_json(INPUTS, {"previous_geographic_lock_sha256": checksum(historical.LOCK), "records": results})


def on_grid(values, source, destination, method):
    return remap(values, *source[1:], *destination, method)


def native_visible(case, green, accepted):
    stac = ROOT / accepted["stac"]
    verify_source(stac, accepted["stac_sha256"])
    item = json.loads(stac.read_bytes())
    bands = [asset(accepted["layers"], "l", band) for band in BANDS]
    native_grid = bands[0][1]
    if any(grid != native_grid for _, grid in bands) or native_grid[1].a != 30 or native_grid[1].e != -30:
        raise ValueError("The 30 m Landsat comparison needs coincident native original footprints")
    values = []
    for channel, (raw, _) in zip(BANDS[:2], bands[:2], strict=True):
        scale = item["assets"][channel]["raster:bands"][0]
        values.append(raw*scale["scale"] + scale["offset"])
    qa = bands[-1][0]
    fields = {r["name"]: r["offset"] for r in item["assets"]["qa_pixel"]["classification:bitfields"]}
    bad = sum(1 << fields[k] for k in ("fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow", "snow", "water"))
    clear = np.isfinite(qa) & ((np.nan_to_num(qa, nan=255).astype(np.uint16)&bad)==0)
    apparent = np.where(clear & (values[0]>0) & (values[1]>0), .48*values[0]+.52*values[1], np.nan)
    optical = {"B03": green, "B04": case["raw_native_assets"]["B04"]}
    g, r = (native.read(optical, case["wrs"]["quantization"], name) for name in ("B03", "B04"))
    if g[1] != r[1]:
        raise ValueError("The reference visible MSI bands have different georeferencing")
    return apparent, native_grid, .48*g[0]+.52*r[0], r[1]


def visible_inputs(case, raw_pan, green, accepted):
    apparent, native_grid, msi, msi_grid = native_visible(case, green, accepted)
    pan, pan_grid = open_raster(raw_pan, "p_bands", 1)
    mask, mask_grid = open_raster(raw_pan, "p_mask", 1)
    if pan_grid != mask_grid or pan_grid[1].a != 15 or pan_grid[1].e != -15:
        raise ValueError("PAN receipt is missing its original 15 m support")
    pan = np.where((mask==0) & (pan>0), pan*.0001, np.nan)
    average = lambda z, grid: on_grid(z, grid, native_grid, Resampling.average)
    view = lambda z: on_grid(z, native_grid, pan_grid, Resampling.bilinear)
    full_reference = on_grid(msi, msi_grid, pan_grid, Resampling.average)
    coarse_reference = view(average(msi, msi_grid))
    comparisons = {PAN: (hp(pan), hp(full_reference)), DEGRADED: (hp(view(average(pan, pan_grid))), hp(coarse_reference)),
                   MULTI: (hp(view(apparent)), hp(coarse_reference))}
    return comparisons, pan_grid


def measured_offsets(case, pan, green, record):
    samples, pan_grid = visible_inputs(case, pan, green, record)
    # All three fits use the same physical area and the same optimizer expressed in metres.
    common = np.logical_and.reduce([np.isfinite(x) for sample in samples.values() for x in sample])
    _, frame, _ = pan_grid
    original = next(r for r in case["layers"] if r["side"]=="s" and r["band"]=="B04")
    verify_source(ROOT/original["path"], original["sha256"])
    with rasterio.open(ROOT/original["path"]) as tile:
        split = tile.transform.f + tile.transform.e*tile.height*.5
    rows = frame.f + frame.e*(np.indices(common.shape)[0]+.5)
    estimates = {k: [] for k in ALTERNATIVES}
    for north in (True, False):
        train = common & ((rows > split) != north)
        for name, (target, source) in samples.items():
            d, start, end = fit_shift(target, source, train)
            estimates[name].append({"measurement_shift_row_col_metres": (d*15).tolist(), "n_common_training_pixels": int(train.sum()),
                                    "calibration_highpass_correlation": [start, end]})
        estimates[ZERO].append({"measurement_shift_row_col_metres": [0., 0.]})
    return estimates


def evaluate(case, row, original, pan, green, record, extra=None):
    try:
        estimated = measured_offsets(case, pan, green, record)
    except ValueError as e:
        if "Too little independent PAN and MSI support" not in str(e):
            raise
        return {"status": "insufficient_common_spatial_support"}
    estimated = {"registered_15m_pan": original} | estimated | (extra or {})
    prepared = {id(d): list(swir.area.prepare_transfer(case, d)) for d in estimated.values()}
    common_receivers = np.logical_and.reduce([part[5] for part in prepared.values()])
    for part in prepared.values():
        fields = (*part[7:10], *(v for geometry in part[6] for v in geometry),
                  *(v for geometry in part[10] for v in geometry))
        for field in fields:
            common_receivers &= np.isfinite(field).all(axis=-1)
    y_grid, x_grid = np.indices(common_receivers.shape)
    south = y_grid >= common_receivers.shape[0]//2
    quadrants = 2*south + (x_grid >= common_receivers.shape[1]//2)
    common_folds = []
    for block in row["overlap_folds"]:
        here = quadrants == block["quadrant"]
        receivers = int(np.count_nonzero(here & common_receivers))
        outside = common_receivers & (ndimage.distance_transform_edt(~here, sampling=30.) >= 600.)
        if receivers >= 100 and len(thin(outside, 8)[0]) >= 32:
            common_folds.append(block | {"n": receivers, "original_n": block["n"]})
    if not common_folds:
        return {"status": "no_common_32_donor_folds"}
    for part in prepared.values():
        part[5] = common_receivers
    shared = row | {"overlap_folds": common_folds}
    with patch.object(swir.area, "prepare_transfer", lambda _, directions: prepared[id(directions)]):
        predictions = {name: list(swir.observed_products(case, shared, value)) for name, value in estimated.items()}
    shortwave = swir.raster_inputs(case)[swir.SWIR2]
    tests = []
    for i, fold in enumerate(common_folds):
        q = fold["quadrant"]
        _, receiver, truth, frame, _, _ = predictions["registered_15m_pan"][i]
        proof = {}
        shifted = {}
        for name, times in predictions.items():
            _, other_receiver, other_truth, _, candidates, _ = times[i]
            np.testing.assert_array_equal(other_receiver, receiver)
            np.testing.assert_array_equal(other_truth, truth)
            proof[name] = metrics(candidates[swir.PHYSICAL], truth)
            shifted[name] = swir.moved(shortwave[1], estimated[name][q//2]["measurement_shift_row_col_metres"], frame)
        common = np.isfinite(shortwave[0]+shortwave[1]) & np.logical_and.reduce([np.isfinite(v) for v in shifted.values()])
        train = common & (south == (q//2 == 0))
        scaled = swir.standardize(*shortwave, shortwave[1], train)
        test = common & receiver
        independent = None
        if scaled is not None and test.sum() >= 128:
            dst, baseline, *_ = scaled
            y, score = dst[test], baseline[test]
            scale = np.median(abs(shortwave[1][train] - np.median(shortwave[1][train])))
            independent = {"n": int(test.sum()), "mae": {name: float(np.mean(abs(y - score - (s[test]-shortwave[1][test])/scale)))
                                                           for name, s in shifted.items()}}
        tests.append({"quadrant": q, "n": int(receiver.sum()), "original_n": fold["original_n"],
                      "limited_donor_scores": {"32": proof}, "independent_swir2": independent})
    return {"status": "scored", "fit_measurements": estimated, "overlap_folds": tests}


def run(action):
    frozen, inputs, geometry, rows = cases()
    if action == "collect":
        collect(frozen, inputs, rows)
        return
    receipt = json.loads(INPUTS.read_bytes())
    verify_source(historical.LOCK, receipt["previous_geographic_lock_sha256"])
    acquired = {(r["area"], r["day"]): r for r in receipt["records"]}
    results = []
    for row in rows:
        a, d = row["area"], row["day"]
        original = acquired[a, d]
        result = {"status": "incomplete_original_visible_inputs"}
        if all(x["status"] == "ok" for x in original["layers"]):
            key = f"{row['site']}:{d}"
            result = evaluate(inputs[row["site"], d], row, geometry["measured"][key], geometry["source_crops"][key],
                              geometry["green"][key], original)
        results.append({"area": a, "day": d} | result)
        print(a, d, result["status"], flush=True)
    scored = [r for r in results if r["status"] == "scored"]
    independent = []
    for r in scored:
        clear = [f["independent_swir2"] for f in r["overlap_folds"] if f["independent_swir2"]]
        if clear:
            independent.append({"area": r["area"], "day": r["day"], "scores": {name: {"mae": float(np.mean([f["mae"][name] for f in clear]))}
                                                                                 for name in ("registered_15m_pan", *ALTERNATIVES)}})
    dates = rules.table(scored)
    with patch.multiple(paired, CANDIDATE=PAN, METRICS=paired.METRICS+(NIRV_STATISTIC,)):
        optical_summary = paired.robust_summary(dates)
    with patch.multiple(paired, CANDIDATE=PAN, METRICS=("mae",)):
        independent_summary = paired.robust_summary(independent)
    write_json(OUT, {"scope": "retrospective physical control in the two original external regions",
                     "input_manifest_sha256": checksum(INPUTS), "n_original_anchor_dates": len(rows),
                     "optical": optical_summary, "independent_swir2": independent_summary, "dates": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("collect", "score"))
    run(cli.parse_args().action)
