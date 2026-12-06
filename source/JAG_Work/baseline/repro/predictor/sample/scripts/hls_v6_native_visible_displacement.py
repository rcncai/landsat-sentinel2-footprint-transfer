"""Measure Landsat/MSI displacement without PAN and test it in an independent SWIR band."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

from affine import Affine
import numpy as np
import rasterio
from rasterio.enums import Resampling

import hls_v6_area_native_multispectral_geometry as physical
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_paired_native_statistics as paired
import hls_v6_prospective_geometry_execution as execution
import hls_v6_prospective_native_visible_inputs as new_inputs
import hls_v6_prospective_switch_intervals as registration
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import fit_shift, hp
from scientific_replay import verify_source


LOCK = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_VISIBLE_GEOMETRY_REGISTRATION.json"
OUT = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_VISIBLE_GEOMETRY_RESULTS.json"
ARCHIVE = RESULTS / "PAN_AREA_NATIVE_VISIBLE_PRODUCT_REPLAY.json"
METHOD = "native_30m_visible_measured_offset"
REVERSE = "same_magnitude_reversed"
ZERO = "zero_offset"
VECTORS = (METHOD, REVERSE, ZERO)


def measure(case, green, record):
    oli, native_grid, msi, msi_grid = physical.native_visible(case, green, record)
    template = next(r for r in case["layers"] if (r["side"], r["band"]) == ("s", "B04"))
    verify_source(ROOT/template["path"], template["sha256"])
    with rasterio.open(ROOT/template["path"]) as frame:
        lattice = (frame.height*2, frame.width*2), frame.transform*Affine.scale(.5), frame.crs
    # Both values contain only 30 m pixel support. The 15 m numerical lattice permits subpixel shifts.
    camera = physical.on_grid(msi, msi_grid, native_grid, Resampling.average)
    target, source = [hp(physical.on_grid(x, native_grid, lattice, Resampling.bilinear)) for x in (oli, camera)]
    north = np.indices(target.shape)[0] < target.shape[0]//2
    results = []
    for train in (~north, north):
        valid = train & np.isfinite(target+source)
        if valid.sum() < 4000:
            return None
        displacement, initial, final = fit_shift(target, source, train)
        if initial < .60 or not np.isfinite([initial, final, *displacement]).all():
            return None
        results.append({"measurement_shift_row_col_metres": (displacement*15.).tolist(),
                        "training_pixels": int(valid.sum()), "training_correlation": [initial, final]})
    return results


def swir_test(case, directions, quality):
    reflectance = swir.raster_inputs(case)[swir.SWIR2]
    native_l30, native_s30 = reflectance
    support, ancillary = quality
    y = np.indices(support.shape)[0]
    for half, chosen in enumerate(directions):
        vec = np.asarray(chosen["measurement_shift_row_col_metres"])
        labels = dict(zip(VECTORS, (vec, -vec, np.zeros(2)), strict=True))
        estimates = {name: swir.moved(native_s30, shift, ancillary) for name, shift in labels.items()}
        common = support & np.isfinite(native_l30) & np.logical_and.reduce([np.isfinite(v) for v in estimates.values()])
        own = (y >= support.shape[0]//2) == bool(half)
        train, test = common & ~own, common & own
        fit = swir.standardize(native_l30, native_s30, native_s30, train)
        if fit is None or test.sum() < 128:
            continue
        target, baseline, *_ = fit
        center = np.median(native_s30[train])
        width = np.median(abs(native_s30[train]-center))
        errors = {name: float(np.mean(abs(target[test]-(v[test]-center)/width))) for name, v in estimates.items()}
        yield {"half": half, "n": int(test.sum()), "mae": errors}


def archive_product():
    _, cases, geometry, dated = physical.cases()
    raw = json.loads(physical.INPUTS.read_bytes())
    records = {(r["area"], r["day"]): r for r in raw["records"]}
    output = []
    for row in dated:
        key = row["area"], row["day"]
        source = row["site"], row["day"]
        label = ":".join(source)
        args = cases[source], geometry["green"][label], records[key]
        fitted = measure(*args)
        observation = {"status": "insufficient_native_30m_support"}
        if fitted:
            observation = physical.evaluate(args[0], row, geometry["measured"][label], geometry["source_crops"][label],
                                            args[1], args[2], {METHOD: fitted})
        output.append({"area": key[0], "day": key[1], **observation})
        print(*key, observation["status"], flush=True)
    dates = physical.rules.table([r for r in output if r["status"] == "scored"])
    with patch.multiple(paired, CANDIDATE=METHOD, METRICS=paired.METRICS+(physical.NIRV_STATISTIC,)):
        result = paired.robust_summary(dates)
    write_json(ARCHIVE, {"scope": "previously opened product data, native shift fitted without any PAN observation",
                         "visible_receipts_sha256": checksum(physical.INPUTS), "dates": output, "product": result})


def freeze():
    if OUT.exists() or LOCK.exists() or execution.OUT.exists():
        raise FileExistsError("Register the independent physical check before opening any new score")
    files = (Path(__file__), Path(physical.__file__), Path(swir.__file__), execution.LOCK, new_inputs.OUT,
             new_inputs.LANDSAT, execution.HLS, registration.OUT, registration.ANCHORS)
    write_json(LOCK, {"frozen_utc": datetime.now(timezone.utc).isoformat(), "method": METHOD, "control_vectors": [REVERSE, ZERO],
                      "files_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in files},
                      "purpose": "independent SWIR2 geometry confirmation using visible inputs; no narrow-NIR scoring"})


def prospective_geometry():
    for file, digest in json.loads(LOCK.read_bytes())["files_sha256"].items():
        verify_source(ROOT/file, digest)
    ready = json.loads(new_inputs.OUT.read_bytes())
    landsat = json.loads(new_inputs.LANDSAT.read_bytes())
    masks = json.loads(registration.ANCHORS.read_bytes())["records"]
    cases, dates, qualities = ({(r["area"], r["day"]): r for r in data} for data in
                               (json.loads(execution.HLS.read_bytes())["dates"], landsat["records"], masks))
    study, rows = [], []
    for raw_key in ready["exact_complete_dates"]:
        key = tuple(raw_key)
        case, green = cases[key], ready["native_sentinel_green"][":".join(key)]
        shifts = measure(case, green, dates[key])
        inspected = list(swir_test(case, shifts, registration.anchor_support(qualities[key]))) if shifts else []
        row = {"area": key[0], "day": key[1], "fitted_visible_offsets": shifts, "independent_swir2": inspected}
        rows.append(row)
        if inspected:
            losses = {name: {"mae": float(np.mean([r["mae"][name] for r in inspected]))} for name in VECTORS}
            study.append(row | {"scores": losses})
        print(*key, len(inspected), flush=True)
    with patch.multiple(paired, CANDIDATE=METHOD, METRICS=("mae",)):
        summaries = paired.robust_summary(study)
    write_json(OUT, {"registration_sha256": checksum(LOCK), "independent_swir2_dates": summaries,
                     "n_new_target_nir_scores": 0, "dates": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("archive-product", "freeze", "geometry"))
    action = cli.parse_args().action
    {"archive-product": archive_product, "freeze": freeze, "geometry": prospective_geometry}[action]()
