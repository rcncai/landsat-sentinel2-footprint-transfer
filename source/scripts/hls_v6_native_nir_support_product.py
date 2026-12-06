"""Test native B08 detail filtering while retaining every observed B8A parent mean."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage
from rasterio.enums import Resampling

import hls_v6_landsat8_c1_prospective_trial as trial
import hls_v6_native_nir_band_alignment as sensor
import hls_v6_sedoo_pan_resolution_attribution as scale
from hls_v5_products import checksum
from hls_v6_atmosphere import normal_factor, prepared_alternative
from hls_v6_inputs import ROOT, write_json
from hls_v6_pan_sparse_transfer import SHIFTS
from hls_v6_pareto_case import metrics
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = trial.inputs.BASE / "NATIVE_B08_RESPONSE_PRODUCT_DIAGNOSTIC.json"
RADIOMETRY = trial.new_method.radiometry
P = trial.PRIOR
AREA = P.area
TEMPORAL = P.temporal
PROCESS = RADIOMETRY.transfer
SHARP = scale.MATCHED
RIDGE = RADIOMETRY.RIDGE_SPECTRAL
FILTERS = (sensor.APPLIED, sensor.OPPOSITE, sensor.SYMMETRIC, "isotropic_equal_variance_filter")


def shift(values, d):
    return ndimage.shift(values, d, order=1, mode="constant", cval=np.nan, prefilter=False)


def filters(observed, d):
    moved, reverse = shift(observed, d), shift(observed, -d)
    variance = float(np.mean(abs(d)))
    kernel = np.array([variance / 2., 1. - variance, variance / 2.])
    isotropic = ndimage.convolve(observed, np.outer(kernel, kernel), mode="constant", cval=np.nan)
    return dict(zip(FILTERS, (moved, reverse, .5 * (moved + reverse), isotropic), strict=True))


def conserve(original, changed, wide_grid, narrow, narrow_grid, old_fine):
    mean = remap(changed, *wide_grid[1:], *narrow_grid, Resampling.average)
    complete = remap((np.isfinite(changed) & np.isfinite(original)).astype(float),
                     *wide_grid[1:], *narrow_grid, Resampling.average) >= 1. - 1e-12
    viable = complete & np.isfinite(narrow + mean) & (mean > .03) & (narrow > .03)
    coef = np.divide(narrow, mean, out=np.full_like(narrow, np.nan), where=viable)
    ratio = remap(coef, *narrow_grid[1:], *wide_grid, Resampling.nearest)
    fine = np.where(np.isfinite(ratio) & np.isfinite(old_fine), changed * ratio, old_fine)
    recovered = remap(fine, *wide_grid[1:], *narrow_grid, Resampling.average)
    check = np.isfinite(narrow + recovered) & (narrow > .03)
    err = float(np.max(abs(recovered[check] - narrow[check])))
    if err > 1e-7 or not np.array_equal(np.isfinite(fine), np.isfinite(old_fine)):
        raise ValueError("Filtering the wide band altered the conserved narrow-band support")
    return fine, err


def prepared_variants(case, original, directions, details):
    (values, wide_grid), (narrow, narrow_grid), _ = sensor.native_inputs(case)
    raw, _, frame, *_ = original
    optical, *_, platform = prepared_alternative(case["alternate"], case)
    nbar = SHIFTS[platform][1][0] * normal_factor(optical, "B8A")
    unaltered = remap(narrow, *narrow_grid[1:], *frame, Resampling.average)
    existing, _ = AREA.native.conserved_sharpen(values, wide_grid, narrow, narrow_grid)
    layers = {name: [] for name in FILTERS}
    checks = {name: [] for name in FILTERS}
    for half, (direction, detail) in enumerate(zip(directions, details["halves"], strict=True)):
        shift_on_map = direction["measurement_shift_row_col_metres"]
        d = np.asarray(detail["relative_shift_row_col_metres"]) / sensor.PIXEL
        old, direct = original[10][half]
        for name, transformed in filters(values, d).items():
            fine, err = conserve(values, transformed, wide_grid, narrow, narrow_grid, existing)
            on_target = AREA.area_footprint(case["wrs"], frame, (fine, *wide_grid[1:]), shift_on_map)
            expanded = raw[..., 1] + nbar * (on_target - unaltered)
            layers[name].append((AREA.replace_nir(old, expanded), direct))
            checks[name].append(err)
    return {SHARP: original, **{name: (*original[:10], value) for name, value in layers.items()}}, checks


def ridge(band_data, features, residual, weights, groups, ties, receiving):
    red, nir = (RADIOMETRY.two_band_gain(features[ties], signal, weights, groups, features[receiving]) for signal in residual.T)
    return np.clip(band_data * np.exp(np.column_stack((red, nir))), .00005, 1.)


def scene(case, opening, offset, quality, details):
    original_shift = offset["offsets"][P.geometry.PAN]
    matched_shift = offset["offsets"][P.geometry.physical.DEGRADED]
    raw, truth, frame, zero, _, receiving, *_ = AREA.prepare_transfer(case, original_shift)
    prepared = AREA.prepare_transfer(case, matched_shift)
    arrangements, conserved = prepared_variants(case, prepared, matched_shift, details)
    short = RADIOMETRY.shortwave(case, frame)
    pan, seen = RADIOMETRY.pan.synchronized_pan(case, frame, offset["panchromatic"], offset["sentinel_visible"], matched_shift)
    allowed, quality_grid = TEMPORAL.registration.anchor_support(quality)
    if frame[:2] != quality_grid[:2] or not TEMPORAL.registration.same_projected_mapping(quality_grid[2], frame[2].to_wkt()):
        raise ValueError("The real NIRv anchor has different map coordinates")
    y, x = np.indices(frame[0])
    zone = 2 * (y >= frame[0][0] // 2) + (x >= frame[0][1] // 2)
    records, coordinates, values = [], [], []
    for record in opening["overlap_folds"]:
        q = record["quadrant"]
        local = zone == q
        use = receiving & local
        apart = receiving & (ndimage.distance_transform_edt(~local, sampling=30.) >= 600.)
        eligible = PROCESS.thin(apart, 8)
        selected = PROCESS.space_filling_indices(eligible, RADIOMETRY.DONORS)
        ties = tuple(v[selected] for v in eligible)
        weights = 1. / (1. + (((zero[ties] - raw[ties]) / [.003, .010]) ** 2).mean(axis=1))
        dimension = matched_shift[q // 2]["measurement_shift_row_col_metres"]
        observed, *_ = RADIOMETRY.observations(pan, seen[q // 2], short, dimension, frame, apart, use)
        features = np.stack((observed[RADIOMETRY.PAN_ONLY], observed[RADIOMETRY.SWIR_ONLY]), axis=-1)
        target = truth[use]
        predictions = {"official": raw[use]}
        for name, fields in arrangements.items():
            result, remains, group = RADIOMETRY.donor_predictions(fields, q, ties, weights, truth[ties], use)
            predictions[name] = result
            predictions[RIDGE if name == SHARP else f"ridge_with_{name}"] = ridge(result, features, remains, weights, group, ties, use)
        if record["n"] != len(target):
            raise ValueError("A detail comparison changed the original held-out map pixels")
        scores = {name: metrics(v, target) for name, v in predictions.items()}
        original = record["limited_donor_scores"]["32"]
        for name in ("official", SHARP, RIDGE):
            P.scorer.area.recompare(scores[name], original[name])
        diagnostic = {}
        for name in FILTERS:
            n = f"ridge_with_{name}"
            change = predictions[n][:, 1] - predictions[RIDGE][:, 1]
            residual = abs(predictions[RIDGE][:, 1] - target[:, 1])
            final = abs(predictions[n][:, 1] - target[:, 1])
            diagnostic[name] = {"mean_abs_reflectance_change": float(np.mean(abs(change))),
                                "reference_only_pixelwise_selection_gain": float(np.maximum(residual - final, 0.).mean())}
        records.append({"quadrant": q, "n": len(target), "limited_donor_scores": {"32": scores}, "reference_aided_diagnostic": diagnostic})
        yy, xx = np.where(use)
        keep = allowed[use]
        east, north = frame[1] * (xx[keep] + .5, yy[keep] + .5)
        coordinates.append(np.floor(np.column_stack((east, north)) / 30.).astype(np.int64))
        values.append(np.column_stack((TEMPORAL.nirv(target), *(TEMPORAL.nirv(v) for v in predictions.values())))[keep])
    xy, bands = np.concatenate(coordinates), np.concatenate(values)
    plane = {"keys": xy[:, 0] * 1_000_000 + xy[:, 1], "coordinates": xy, "values": bands, "crs": frame[2].to_wkt()}
    return {"area": case["area"], "site": case["area"], "day": case["day"], "overlap_folds": records, "max_20m_parent_mean_error": conserved}, plane


def change(endpoint, evaluated, original, names):
    anchor = original["sentinel_day"]
    reference = TEMPORAL.reference.observation(endpoint["layers"], TEMPORAL.registration.l30_support({"layers": endpoint["quality_layers"]}))
    first, last = (evaluated, reference) if anchor == original["dates"][0] else (reference, evaluated)
    a, b, support = TEMPORAL.aggregate_intersection(first, last)
    if len(a) != original["n_90m_cells"] or support != original["n_30m_pixels"]:
        raise ValueError("A detail comparison changed the 90 m real reference support")
    truth = b[:, 0] - a[:, 0]
    alternatives = b[:, :1] - a[:, 1:] if anchor == original["dates"][0] else b[:, 1:] - a[:, :1]
    scores = {name: TEMPORAL.values_change(column, truth) for name, column in zip(names, alternatives.T, strict=True)}
    for name in ("official", SHARP, RIDGE):
        TEMPORAL.verify_scores(scores[name], original["scores"][name])
    return {k: original[k] for k in ("area", "dates", "sentinel_day", "n_90m_cells")} | {"scores": scores}


def compare(spatial, temporal):
    tables = {}
    registry = P.scorer.paired
    dated = P.scorer.rules.table(spatial)
    for name in (sensor.SYMMETRIC, f"ridge_with_{sensor.SYMMETRIC}", "isotropic_equal_variance_filter", "ridge_with_isotropic_equal_variance_filter"):
        with patch.multiple(registry, CANDIDATE=name, METRICS=P.scorer.MEASURES):
            same_day = registry.robust_summary(dated)
        with patch.multiple(registry, CANDIDATE=name, METRICS=TEMPORAL.METRICS):
            switch = registry.robust_summary(temporal)
        tables[name] = {"same_day": same_day, "actual_nirv_switch": switch}
    return tables


def run(sample):
    phase = trial.inputs.read(sensor.OUT)
    for name, digest in phase["source_manifest_sha256"].items():
        verify_source(ROOT / name, digest)
    recent = (trial.OUT, trial.inputs.INPUTS, trial.measured.OUT, trial.inputs.quality.OUT, trial.inputs.SWITCH_INPUTS)
    older = (RADIOMETRY.COVARIANCE_OUT, P.data.INPUTS, P.geometry.OUT, P.cohort.QUALITY, P.data.ENDPOINTS)
    by_day = trial.inputs.by_date(phase["dates"])
    dated, intervals, used = [], [], {}
    for group in ((recent,) if sample else (recent, older)):
        results = trial.inputs.read(group[0])
        sources, offsets, quality, endpoints = [trial.inputs.by_date(trial.inputs.read(p)[k])
                                                for p, k in zip(group[1:], ("dates", "dates", "records", "dates"), strict=True)]
        spatial, temporal = results["dates"], results["intervals"]
        if group == older:
            verify_source(P.OUT, results["freeze_sha256"])
            found = {(r["area"], *r["dates"]): r for r in trial.inputs.read(P.OUT)["intervals"]}
            details = []
            for row in temporal:
                base = found[row["area"], *row["dates"]]
                if base["n_90m_cells"] != row["n_90m_cells"]:
                    raise ValueError("An archived radiometric comparison changed the original NIRv coverage")
                details.append(row | {k: base[k] for k in ("sentinel_day", "n_30m_pixels")})
            temporal = details
            used[P.OUT.relative_to(ROOT).as_posix()] = checksum(P.OUT)
        if sample:
            temporal = [max((r for r in temporal if r["area"] == region), key=lambda r: r["n_90m_cells"])
                        for region in sorted({r["area"] for r in temporal})]
            selected = {(r["area"], r["sentinel_day"]) for r in temporal}
            spatial = [r for r in spatial if (r["area"], r["day"]) in selected]
        scenes = {}
        for row in spatial:
            key = row["area"], row["day"]
            details = by_day[key]
            if details["status"] != "scored":
                raise ValueError("The requested date has no independently measured native response")
            for r in trial.with_asset_receipts(sources[key]):
                verify_source(ROOT / r["path"], r["sha256"])
            result, model = scene(sources[key], row, offsets[key], quality[key], details)
            names = list(result["overlap_folds"][0]["limited_donor_scores"]["32"])
            dated.append(result)
            scenes[key] = model
            print(*key, "reproduced", len(result["overlap_folds"]), flush=True)
        for row in temporal:
            area, anchor = row["area"], row["sentinel_day"]
            another = next(day for day in row["dates"] if day != anchor)
            extra = endpoints[area, another]
            for r in (*extra["layers"], *extra["quality_layers"]):
                verify_source(ROOT / r["path"], r["sha256"])
            intervals.append(change(extra, scenes[area, anchor], row, names))
        used.update({p.relative_to(ROOT).as_posix(): checksum(p) for p in group})
    comparisons = compare(dated, intervals)
    results = {"scope": "previously opened observational product data; 32 fixed donors and fixed source-visible plus SWIR strong control",
               "source_inputs_sha256": used | {sensor.OUT.relative_to(ROOT).as_posix(): checksum(sensor.OUT)},
               "code_sha256": checksum(Path(__file__)), "dates": dated, "intervals": intervals, "comparisons": comparisons}
    target = OUT.with_name("NATIVE_B08_RESPONSE_PRODUCT_REPLAY_SAMPLE.json") if sample else OUT
    write_json(target, results)
    for name, row in comparisons.items():
        a, b = row["same_day"], row["actual_nirv_switch"]
        print(name, a["mean_date_scores"][name]["nir_mae"], b["mean_date_scores"][name]["mae"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    run(parser.parse_args().sample)
