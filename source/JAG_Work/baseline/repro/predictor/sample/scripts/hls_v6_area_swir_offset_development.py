"""Test additional SWIR displacement information on already opened HLS panels."""

import argparse
from contextlib import nullcontext
import json
from statistics import fmean
from unittest.mock import patch

from affine import Affine
import numpy as np
from rasterio.enums import Resampling
from scipy import ndimage

import hls_v6_area_average_attribution as factorial
import hls_v6_area_native_four_region_product as previous
import hls_v6_area_native_fresh_execution as fresh
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_blend_area_footprint as area
import hls_v6_native_visible_product_validation as trial
import hls_v6_paired_native_statistics as paired
import hls_v6_pareto_statistics as rules
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import fit_shift
from hls_v6_pareto_case import asset, metrics
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_SWIR_OFFSET_DEVELOPMENT.json"
SOURCE = "area_shift_from_swir1"
MEAN = "area_equal_mean_visible_and_swir1_displacement"
VISIBLE = area.AREA_MEASURED
SHIFT = "measurement_shift_row_col_metres"
OFFICIAL = ("official", VISIBLE)
VISIBLE_PROCESS = fresh.FACTOR_CONTROLS
SPATIAL = previous.SPATIAL_METRICS
TEMPORAL = previous.TIME_METRICS


def registered_headroom(panel_days, panel_intervals, following_days, following_intervals):
    history = json.loads(previous.REPLAY.read_bytes())
    prior_days = {(v["area"], v["day"]): v for v in history["same_day_factor_replays"]}
    prior_times = {(v["area"], *v["dates"]): v for v in history["interval_factor_replays"]}
    groups = []
    for records, extra, key, measure, lookup in (
        (panel_days, prior_days, lambda x: (x["area"], x["day"]), "nir_mae",
         lambda row, i, metric: fmean(v["states"][str(i)][metric] for v in row["folds"])),
        (panel_intervals, prior_times, lambda x: (x["area"], *x["dates"]), "mae",
         lambda row, i, metric: row["states"][str(i)][metric]),
    ):
        rows = []
        for record in records:
            book = extra[key(record)]
            vals = {v: s[measure] for v, s in record["scores"].items() if v not in (
                "official", "published_red", "same_magnitude_opposite_direction")}
            vals |= {v: lookup(book, i, measure) for i, v in VISIBLE_PROCESS.items()}
            rows.append((record["area"], vals))
        already = following_days if measure == "nir_mae" else following_intervals
        for record in already:
            rows.append((record["area"], {v: record["scores"][v][measure] for v in rows[0][1]}))
        methods = tuple(rows[0][1])
        smallest = min(methods, key=lambda v: fmean(s[v] for _, s in rows))
        by_region = dict.fromkeys(region for region, _ in rows)
        for region in by_region:
            train = [s for a, s in rows if a != region]
            learned = min(methods, key=lambda v: fmean(s[v] for s in train))
            held = [s for a, s in rows if a == region]
            by_region[region] = {"n": len(held), "method_selected_in_the_other_three_areas": learned,
                                 "mae": fmean(s[learned] for s in held),
                                 "oracle_mae": fmean(min(s.values()) for s in held)}
        reference = fmean(s[smallest] for _, s in rows)
        desired = [s[smallest] - min(s.values()) for _, s in rows]
        groups.append({"metric": measure, "n": len(rows), "best_fixed_method": smallest, "best_fixed_mae": reference,
                       "oracle_reference_using_gain": fmean(desired), "n_oracle_strictly_better": sum(v > 1e-12 for v in desired),
                       "leave_one_region_out": by_region, "methods": methods})
    return groups


def displacement(shortwave, frame, initial):
    # Resample only the estimation lattice. Both observations still have 30 m support.
    shape, transform, crs = frame
    lattice = ((shape[0]*2, shape[1]*2), transform*Affine.scale(.5), crs)
    left, right = [trial.visible.physical.on_grid(v, frame, lattice, Resampling.bilinear) for v in shortwave]
    top = np.indices(left.shape)[0] < left.shape[0]//2
    output = []
    for index, train in enumerate((~top, top)):
        shared = train & np.isfinite(left + right)
        if shared.sum() < 4000:
            output.append(initial[index] | {"used_visible_fallback": True})
            continue
        scale = abs(lattice[1].a)
        change, start, end = fit_shift(left, right, train)
        if not np.isfinite([*change, start, end]).all() or start < .60 or end < start:
            output.append(initial[index] | {"used_visible_fallback": True})
        else:
            output.append({SHIFT: (change*scale).tolist(), "used_visible_fallback": False,
                           "training_pixels": int(shared.sum()), "training_correlation": [start, end]})
    return output


def independent_swir2(images, direction_groups, qualification, frame):
    support, _ = qualification
    actual, original = images
    yy = np.indices(support.shape)[0]
    evidence = []
    for side in range(2):
        shifts = {name: swir.moved(original, collection[side][SHIFT], frame) for name, collection in direction_groups.items()}
        common = support & np.isfinite(actual) & np.isfinite(original) & np.logical_and.reduce(
            [np.isfinite(v) for v in shifts.values()])
        own = (yy >= support.shape[0]//2) == bool(side)
        train, seen = common & ~own, common & own
        calibrated = swir.standardize(actual, original, original, train)
        if calibrated is None or seen.sum() < 128:
            continue
        target = calibrated[0]
        center = np.median(original[train])
        bias = np.median(abs(original[train]-center))
        per_shift = {name: float(np.mean(abs(target[seen] - (view[seen]-center)/bias))) for name, view in shifts.items()}
        evidence.append({"half": side, "n": int(seen.sum()), "loss": per_shift})
    return evidence


def common_receivers(prepared, expected):
    reference = prepared[VISIBLE][1]
    original = prepared[VISIBLE][5]
    masks = [np.isfinite(q).all(axis=-1)
             for values in prepared.values()
             for q in (*values[6][0], *values[6][1], *values[10][0], *values[10][1])]
    common = np.logical_and.reduce([*(v[5] for v in prepared.values()), *masks])
    if not all(np.array_equal(reference, values[1], equal_nan=True) for values in prepared.values()):
        raise ValueError("Geometry candidates changed original reference values")
    yy, xx = np.indices(common.shape)
    q_id = 2*(yy >= common.shape[0]//2) + (xx >= common.shape[1]//2)
    folds, missing = [], []
    for stored in expected["overlap_folds"]:
        q = stored["quadrant"]
        local = q_id == q
        if (original & local).sum() != stored["n"]:
            raise ValueError("Original receivers changed before comparing alternative displacement")
        n = int((common & local).sum())
        candidates = common & (ndimage.distance_transform_edt(~local, sampling=30.) >= 600.)
        if n < 100 or len(area.build.thin(candidates, 8)[0]) < 32:
            missing.append({"quadrant": q, "original": stored["n"], "common": n})
            continue
        folds.append(stored | {"n": n})
    return common, folds, missing


def product_values(case, shifted, prepared, saved, name):
    bands = []
    with patch.object(area, "prepare_transfer", return_value=prepared):
        for q, mask, states, truth, _ in factorial.replay_products(case, saved, shifted):
            outputs = {name: states[7], f"{name}_only_native_offset_factor": states[1],
                       f"{name}_no_separate_log_ratio": states[3]}
            if name == VISIBLE:
                outputs = {VISIBLE: states[7], "official": prepared[0][mask]} | {
                    model: states[i] for i, model in VISIBLE_PROCESS.items()}
            bands.append((q, mask, outputs, truth))
    return bands


def exact_native_only(case, shifted, prepared, score):
    captured = []

    def capture(predicted, observed):
        captured.append(predicted)
        return metrics(predicted, observed)

    with patch.multiple(area, prepare_transfer=lambda *args: prepared, metrics=capture):
        checks = list(area.compare(case, score, shifted))
    return {row["quadrant"]: image for row, image in zip(checks, captured[4::5], strict=True)}


def rebuild(case, actual, offsets, eligibility):
    frame = asset(case["layers"], "s", "B04")[1]
    images = swir.raster_inputs(case)
    alternate = displacement(images[swir.SWIR1], frame, offsets)
    intermediate = [{SHIFT: np.mean([a[SHIFT], b[SHIFT]], axis=0).tolist()}
                    for a,b in zip(offsets, alternate, strict=True)]
    geometry = {VISIBLE: offsets, SOURCE: alternate, MEAN: intermediate}
    measured = independent_swir2(images[swir.SWIR2], geometry, eligibility, frame)
    inputs = {name: area.prepare_transfer(case, offset) for name, offset in geometry.items()}
    common, folds, absent = common_receivers(inputs, actual)
    assembled = {**{k: actual[k] for k in ("area", "site", "day")}, "overlap_folds": [],
                 "left_out_folds": absent, "separate_measured_displacements": geometry,
                 "independent_swir2": measured}
    if not folds:
        return assembled, None
    shared = {name: (*values[:5], common, *values[6:]) for name, values in inputs.items()}
    signed = actual | {"overlap_folds": folds}
    all_predictions = {name: product_values(case, geometry[name], values, signed, name)
                       for name, values in shared.items()}
    native = exact_native_only(case, offsets, shared[VISIBLE], signed)
    habitat, _ = eligibility
    locations, temporal_values = [], []
    expected = {q["quadrant"]: q for q in actual["overlap_folds"]}
    for aligned in zip(*all_predictions.values(), strict=True):
        q, mask, _, truth = aligned[0]
        index = q["quadrant"]
        for other, use, _, target in aligned:
            if other != q or not np.array_equal(mask, use) or not np.array_equal(truth, target):
                raise ValueError("The geometry comparisons must retain identical donors and receiver pixels")
        products = {k: v for _, _, vals, _ in aligned for k, v in vals.items()}
        products[area.AREA_NO_NATIVE] = native[index]
        scores = {name: metrics(estimate, truth) for name, estimate in products.items()}
        if np.array_equal(common, inputs[VISIBLE][5]):
            old = expected[index]["limited_donor_scores"]["32"]
            for name in scores.keys() & old.keys():
                trial.spatial.area.recompare(scores[name], old[name])
        main = scores[VISIBLE]["nir_mae"]
        stack = np.stack([abs(products[name][:, 1]-truth[:, 1]) for name in (VISIBLE, SOURCE, MEAN)])
        assembled["overlap_folds"].append({"quadrant": index, "n": q["n"], "limited_donor_scores": {"32": scores},
                                            "reference_using_offset_oracle_gain": main-float(np.mean(stack.min(axis=0)))})
        y, x = np.where(mask)
        shared_use = habitat[mask]
        east, north = frame[1]*(x[shared_use]+.5, y[shared_use]+.5)
        locations.append(np.floor(np.column_stack((east, north))/30).astype(np.int64))
        columns = (truth, *(products[name] for name in method_names()))
        temporal_values.append(np.column_stack([trial.temporal.nirv(x.clip(.00005, 1.)) for x in columns])[shared_use])
    xy = np.concatenate(locations)
    keys = xy[:, 0]*1_000_000 + xy[:, 1]
    assert len(keys) == len(set(keys))
    return assembled, {"keys": keys, "coordinates": xy, "values": np.concatenate(temporal_values), "crs": frame[2].to_wkt()}


def method_names():
    proposed = (SOURCE, MEAN)
    return (*OFFICIAL, *VISIBLE_PROCESS.values(), area.AREA_NO_NATIVE,
            *(f"{name}{suffix}" for name in proposed for suffix in ("", "_only_native_offset_factor", "_no_separate_log_ratio")))


def panel(newer, limit=None):
    with (fresh.paths() if newer else nullcontext()):
        published, original_days, _ = previous.verify_report(
            trial.OUT, trial.LOCK, fresh.PLAN if newer else previous.FIXED_PLAN)
        plan_file = fresh.PLAN if newer else previous.FIXED_PLAN
        manifest = json.loads(trial.audit.OUT.read_bytes())["retained_input_hashes"]
        original = json.loads(trial.spatial.PLAN.read_bytes())
        plan = original | {"candidate": VISIBLE, "strongest_same_information_controls": list(method_names()[2:])}
        cases, offsets, qualifier, endpoints = ({(a["area"], a["day"]): a for a in x} for x in
            (json.loads(trial.execution.HLS.read_bytes())["dates"], json.loads(trial.visible.OUT.read_bytes())["dates"],
             json.loads(trial.registration.ANCHORS.read_bytes())["records"], json.loads(trial.endpoints.OUT.read_bytes())["dates"]))
        stored_dates = [r for r in published["dates"] if r["overlap_folds"]][:limit]
        rows, fields, intervals = [], {}, []
        for row in stored_dates:
            k = row["area"], row["day"]
            for filename, digest in manifest[":".join(k)].items():
                verify_source(ROOT/filename, digest)
            qualified = trial.registration.anchor_support(qualifier[k])
            row, value = rebuild(cases[k], row, offsets[k]["fitted_visible_offsets"], qualified)
            rows.append(row)
            if value is not None:
                fields[k] = value
            print(*k, len(row["overlap_folds"]), len(row["left_out_folds"]), flush=True)
        with patch.object(trial.temporal, "PRIOR_GATED", {}):
            for row in published["intervals"]:
                anchor, days, region = row["sentinel_day"], row["dates"], row["area"]
                seen = fields.get((region, anchor))
                if seen is None:
                    continue
                early = days[0] == anchor
                companion = endpoints[region, days[1 if early else 0]]
                other = trial.reference.observation(companion["layers"], trial.registration.l30_support(
                    {"layers": companion["quality_layers"]}))
                first, last = (seen, other) if early else (other, seen)
                observed = trial.temporal.change(first, last, plan, sentinel_first=early, sentinel_last=not early)
                if observed is None:
                    continue
                if observed["n_90m_cells"] == row["n_90m_cells"] and observed["n_30m_pixels"] == row["n_30m_pixels"]:
                    for name in observed["scores"].keys() & row["scores"].keys():
                        trial.temporal.verify_scores(observed["scores"][name], row["scores"][name])
                intervals.append({k: row[k] for k in ("area", "dates", "sentinel_day")} | observed)
        return {"plan_sha256": checksum(plan_file), "published_reference_sha256": checksum(trial.OUT),
                "days": rows, "intervals": intervals, "registered_dates": original_days,
                "registered_intervals": published["intervals"]}


def run(limit):
    old, new = (panel(x, limit) for x in (False, True))
    headroom = registered_headroom(old["registered_dates"], old["registered_intervals"],
                                   new["registered_dates"], new["registered_intervals"])
    measured = old["days"] + new["days"]
    geometry = []
    for row in measured:
        eligible = row["independent_swir2"]
        if eligible:
            geometry.append({"area": row["area"], "day": row["day"], "scores": {
                k: {"mae": fmean(v["loss"][k] for v in eligible)} for k in (VISIBLE, SOURCE, MEAN)
            }})
    days = rules.table(measured)
    time = old["intervals"] + new["intervals"]
    with patch.multiple(paired, CANDIDATE=VISIBLE, METRICS=("mae",)):
        geometry_analysis = paired.robust_summary(geometry)
    with patch.multiple(paired, CANDIDATE=VISIBLE, METRICS=SPATIAL):
        spatial_analysis = paired.robust_summary(days)
    with patch.multiple(paired, CANDIDATE=VISIBLE, METRICS=TEMPORAL):
        time_analysis = paired.robust_summary(time)
    result = {"scope": "retrospective development using previously disclosed study areas",
              "known_fixed_method_choice_headroom_using_reference": headroom,
              "source_locks": {p["plan_sha256"]: p["published_reference_sha256"] for p in (old, new)},
              "same_day": spatial_analysis, "real_nirv_switch": time_analysis,
              "independent_swir2": geometry_analysis, "days": measured, "intervals": time, "geometry": geometry}
    if limit is None:
        if OUT.exists():
            raise FileExistsError(OUT)
        write_json(OUT, result)
    print([(r["metric"], r["best_fixed_mae"], r["oracle_reference_using_gain"]) for r in headroom], flush=True)
    print(len(days), len(time), len(geometry), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Check only this many raw anchors per source panel")
    run(parser.parse_args().limit)
