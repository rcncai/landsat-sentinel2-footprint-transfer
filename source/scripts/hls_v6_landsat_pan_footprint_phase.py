"""Test whether the true WRS phase matters beyond equally filtered 30 m observations."""

from statistics import fmean
from unittest.mock import patch

from affine import Affine
import numpy as np
from rasterio.enums import Resampling

import hls_v6_landsat8_c1_prospective_trial as trial
import hls_v6_sedoo_pan_geometry as geometry
from hls_v5_products import checksum
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset
from scientific_replay import verify_source


OUT = trial.inputs.BASE / "PAN_FOOTPRINT_PHASE_DIAGNOSTIC.json"
PHYSICAL = geometry.physical
DIRECT = PHYSICAL.PAN
TRUE_WRS = PHYSICAL.DEGRADED
OTHER_PHASES = {"offset_east_15m": (15., 0.), "offset_north_15m": (0., 15.), "offset_both_15m": (15., 15.)}
SHIFT = geometry.SHIFT


def compare(case, received, landsat, eligible, green):
    pan_files = received["panchromatic"]
    for record in (*with_asset_receipts(case), *landsat["layers"], *pan_files.values(), green):
        verify_source(ROOT / record["path"], record["sha256"])
    coarse_visible, coarse, synoptic_msi, msi_grid = PHYSICAL.native_visible(case, green, landsat)
    pan, pan_grid = PHYSICAL.open_raster(pan_files, "p_bands", 1)
    qa, qa_grid = PHYSICAL.open_raster(pan_files, "p_mask", 1)
    if pan_grid != qa_grid:
        raise ValueError("The original PAN quality grid does not match the signal")
    pan = np.where((qa == 0) & (pan > 0), pan * .0001, np.nan)
    raw_msi = PHYSICAL.on_grid(synoptic_msi, msi_grid, pan_grid, Resampling.average)
    samples = {DIRECT: (PHYSICAL.hp(pan), PHYSICAL.hp(raw_msi))}
    wshape, transform, crs = coarse
    for name, (east, north) in {TRUE_WRS: (0., 0.), **OTHER_PHASES}.items():
        lattice = wshape, Affine.translation(east, north) * transform, crs
        layers = ((pan, pan_grid), (synoptic_msi, msi_grid))
        averaged = [PHYSICAL.on_grid(values, support, lattice, Resampling.average) for values, support in layers]
        samples[name] = tuple(PHYSICAL.hp(PHYSICAL.on_grid(v, lattice, pan_grid, Resampling.bilinear)) for v in averaged)
    anchor = PHYSICAL.hp(PHYSICAL.on_grid(coarse_visible, coarse, pan_grid, Resampling.bilinear))
    common = np.logical_and.reduce([np.isfinite(anchor), *(np.isfinite(v) for x in samples.values() for v in x)])
    frame = asset(case["layers"], "s", "B04")[1]
    split = frame[1].f + frame[1].e * frame[0][0] * .5
    earth_y = pan_grid[1].f + pan_grid[1].e * (np.indices(common.shape)[0] + .5)
    fits = {name: [] for name in samples}
    for north in (True, False):
        train = common & ((earth_y > split) != north)
        if train.sum() < 4000:
            return {"status": "insufficient_common_training_pixels", "training_pixels": int(train.sum())}
        for name, (target, source) in samples.items():
            movement, before, after = PHYSICAL.fit_shift(target, source, train)
            fits[name].append({SHIFT: (movement * 15.).tolist(), "training_correlation": [before, after], "training_pixels": int(train.sum())})
    shortwave = geometry.swir.raster_inputs(case)[geometry.swir.SWIR2]
    independent = geometry.independent.independent_swir2(shortwave, fits, geometry.anchors.anchor_support(eligible), frame)
    if len(independent) != 2:
        return {"status": "insufficient_common_independent_support", "evaluated_halves": len(independent)}
    loss = {name: {"mae": fmean(x["loss"][name] for x in independent)} for name in fits}
    loss["average_of_three_off_footprint_errors"] = {"mae": fmean(loss[k]["mae"] for k in OTHER_PHASES)}
    return {"status": "scored", "scores": loss, "offsets": fits, "held_out": independent}


def run():
    prior = trial.PRIOR
    base = [(prior.data.INPUTS, "dates"), (prior.geometry.OUT, "dates"), (prior.geometry.LANDSAT, "records"), (prior.cohort.QUALITY, "records")]
    new = [(trial.inputs.INPUTS, "dates"), (trial.measured.OUT, "dates"), (trial.inputs.INPUTS, "dates"), (trial.inputs.quality.OUT, "records")]
    trial.inputs.verified_plan()
    captured = []
    for label, group in (("Landsat 9", base), ("Landsat 8", new)):
        cases, archived, native, masks = [trial.inputs.by_date(trial.inputs.read(f)[key]) for f, key in group]
        for key, saved in archived.items():
            if saved["status"] != "scored_geometry":
                continue
            case = cases[key]
            green = saved["sentinel_visible"]
            landsat = native[key]
            if label == "Landsat 8":
                visible = saved["native_visible_geometry_receipts"]
                case = case | {"raw_native_assets": case["raw_native_assets"] | {"B04": visible["B04"]}}
                green = visible["B03"]
                landsat = case["native_oli"]
            result = compare(case, saved, landsat, masks[key], green)
            captured.append({"area": key[0], "day": key[1], "platform": label, **result})
            print(*key, result["status"], flush=True)
    scored = [r for r in captured if r["status"] == "scored"]
    with patch.multiple(geometry.paired, CANDIDATE=TRUE_WRS, METRICS=("mae",)):
        paired = geometry.paired.robust_summary(scored)
    write_json(OUT, {"scope": "post-disclosure mechanism diagnostic on existing scenes, geometry only",
                     "physical_phases_metres_east_north": OTHER_PHASES, "same_highpass_filter_and_crop": True,
                     "inputs_sha256": {f.relative_to(ROOT).as_posix(): checksum(f) for f, _ in base + new},
                     "dates": captured, "paired": paired})
    print(paired["n_by_area"], flush=True)


if __name__ == "__main__":
    run()
