"""Reproduce frozen predictions and isolate support/aggregation in endpoint substitution.

Full mode reads the immutable project. Fixture mode runs the same imported predictors
from one frozen anchor and one companion L30 window, without downloading assets.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import platform
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from replay import METHODS, digest, load, write_json

SHORT = ("HLS", "A", "B", "G15", "G1", "G2", "R")
COLUMNS = ("L30", *SHORT)
# All predicted 90 m values are accumulated in float64. A conservative round-off
# bound covers four differences of reflectance products with magnitude <= 1.
UNIT_TOL = 32 * np.finfo(np.float64).eps
WRAPPER_VERSION = "2.0"
NUMERICAL_MODES = {"reference": 1e-12, "portable": 1e-10}
PREDICTION_ARRAYS = {"value_30m", "narrow_30m", "anchor_90m", "switch_residual"}
COUNT_DERIVED_SCORES = {"direction_disagreement_fraction", "ndvi_above_point6_area_error_percentage_points"}
DEFAULT_FIXTURE = ("central_uruguay", "2020-01-11")


def packages():
    names = ("numpy", "scipy", "pandas", "rasterio", "affine", "pyproj", "matplotlib",
             "requests", "shapely", "h5py", "openpyxl", "scikit-learn", "Pillow")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    import pyproj
    import rasterio
    return {"python": platform.python_version(), "python_implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(),
            "gdal": rasterio.__gdal_version__, "rasterio_proj": rasterio.__proj_version__,
            "pyproj_proj": pyproj.proj_version_str, "packages": versions}


def assert_exact(expected, actual, label):
    if expected.dtype != actual.dtype or expected.shape != actual.shape or not np.array_equal(expected, actual):
        raise AssertionError(f"{label}: exact check failed (dtype, shape or values)")


def checked_difference(expected, actual, label, absolute):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise AssertionError(f"{label}: shape or dtype changed")
    if not (np.isfinite(expected).all() and np.isfinite(actual).all()):
        raise AssertionError(f"{label}: non-finite prediction or score")
    maxdiff = float(np.max(np.abs(actual - expected), initial=0))
    if maxdiff > absolute:
        raise AssertionError(f"{label}: maxdiff={maxdiff:.17g}; absolute tolerance={absolute:.17g}; rtol=0")
    return maxdiff


def compare_fixture_arrays(frozen, got, absolute):
    if set(frozen.keys()) != set(got.keys()):
        raise AssertionError("Fixture array names changed")
    worst, exact = {}, []
    for name in sorted(frozen.keys()):
        expected, actual = frozen[name], got[name]
        if name not in PREDICTION_ARRAYS:
            assert_exact(expected, actual, name)
            exact.append(name)
            continue

        # Reference observations and operational HLS are copied from locked
        # inputs. Only the calculated prediction columns can vary numerically.
        observation_columns = 1 if name == "switch_residual" else 2
        assert_exact(expected[:, :observation_columns], actual[:, :observation_columns],
                     f"{name}: L30/HLS input-derived columns")
        exact.append(f"{name}[:, :{observation_columns}]")
        worst[name] = checked_difference(expected[:, observation_columns:], actual[:, observation_columns:],
                                         name, absolute)
    return {"max_array_differences": worst, "exact": exact}


def fixture_comparison(out, expected, absolute):
    actual = out / "anchor.npz"
    with np.load(actual) as got, np.load(expected) as frozen:
        differences = compare_fixture_arrays(frozen, got, absolute)
    return {"actual_sha256": digest(actual), "expected_sha256": digest(expected),
            "absolute_tolerance": absolute, "relative_tolerance": 0.0, **differences}


def check_score_row(expected, actual, point, absolute):
    """Check known score rows at the validation boundary of the frozen engine."""
    if expected.keys() != actual.keys():
        raise AssertionError(f"{point}: score keys changed")
    worst, field = 0.0, None
    for name in expected:
        left, right = np.asarray(expected[name]), np.asarray(actual[name])
        label = f"{point}.{name}"
        if name in COUNT_DERIVED_SCORES or left.dtype.kind not in "fc":
            assert_exact(left, right, label)
            continue
        difference = checked_difference(left, right, label, absolute)
        if difference > worst:
            worst, field = difference, label
    return worst, field


def run(workspace, out, fixture_spec=None, *, mode="reference"):
    t0 = perf_counter()
    absolute = NUMERICAL_MODES[mode]
    scoring_checks = {
        "fold": {"rows": 0, "largest_absolute_difference": 0.0, "at": None},
        "interval": {"rows": 0, "largest_absolute_difference": 0.0, "at": None},
    }

    def verify_saved(expected, actual, group, point):
        maxdiff, field = check_score_row(expected, actual, point, absolute)
        stats = scoring_checks[group]
        stats["rows"] += 1
        if maxdiff > stats["largest_absolute_difference"]:
            stats.update(largest_absolute_difference=maxdiff, at=field)

    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(workspace/"scripts"))
    import hls_v6_landsat8_c1_prospective_trial as trial
    from hls_v6_landsat8_c1_independent_replay import ReflectancePixels
    from hls_v6_area_nirv_intervals import PIXELS_PER_90M_CELL
    from scientific_replay import verify_source

    assert trial.ROOT.resolve() == workspace
    read, index = trial.inputs.read, trial.inputs.by_date
    plan = read(trial.inputs.PLAN)
    scored = read(trial.OUT)
    lock = read(trial.inputs.SCORE_LOCK)
    for path, key in ((trial.inputs.PLAN, "freeze_sha256"), (trial.inputs.SCORE_LOCK, "scoring_receipt_sha256")):
        verify_source(path, scored[key])
    for name, expected in lock["files_sha256"].items():
        verify_source(workspace/name, expected)
    cases, geom, qa, endpoints = (index(read(path)[key]) for path, key in (
        (trial.inputs.INPUTS, "dates"), (trial.measured.OUT, "dates"),
        (trial.inputs.quality.OUT, "records"), (trial.inputs.SWITCH_INPUTS, "dates")))
    saved_days = index(scored["dates"])
    all_intervals = {(p["area"], p["sentinel_day"]): p for p in scored["intervals"]}
    spec = load(fixture_spec) if fixture_spec is not None else None
    selected = [tuple(spec["anchor"])] if spec else sorted(saved_days)
    assert len(selected) == (1 if spec else 12)
    required = set(selected)
    for key in selected:
        if key in all_intervals:
            required.update((key[0], day) for day in all_intervals[key]["dates"])
    assets = {}
    for region, day in sorted(required):
        assets.update(lock["input_sha256_by_time_and_region"][f"{region}:{day}"])
    for name, expected in assets.items():
        verify_source(workspace/name, expected)
    if spec:
        for name, expected in spec["file_sha256"].items():
            verify_source(workspace/name, expected)
    source = trial.PRIOR.scorer.route.REFERENCE
    spectra = pd.read_csv(source)
    temporal, area = trial.PRIOR.temporal, trial.PRIOR.area
    indices = [0, *(1 + temporal.methods(plan).index(METHODS[name]) for name in SHORT)]
    by_day = []
    raw = out/"arrays"
    raw.mkdir(exist_ok=True)
    for region, day in selected:
        key = region, day
        captures = []
        donor_fn = trial.new_method.radiometry.donor_predictions

        def record_donors(geometry, quadrant, ties, weights, labels, receiving):
            # Observe the original selector; all predictor calls remain unchanged.
            assert len(ties[0]) == 32 and not receiving[ties].any()
            assert np.min(np.hypot(np.maximum(0, (receiving.shape[0]//2 - ties[0]) if quadrant >= 2
                                             else ties[0] - (receiving.shape[0]//2 - 1)),
                                  np.maximum(0, (receiving.shape[1]//2 - ties[1]) if quadrant % 2
                                             else ties[1] - (receiving.shape[1]//2 - 1)))) >= 20
            captures.extend(zip(np.full(len(ties[0]), quadrant), *ties, strict=True))
            return donor_fn(geometry, quadrant, ties, weights, labels, receiving)

        with patch.object(temporal, "PixelMetrics", ReflectancePixels), \
             patch.object(trial.new_method.radiometry, "donor_predictions", record_donors):
            detail, outgoing = trial.new_method.issue(cases[key], geom[key], qa[key], spectra, plan)
        reference = saved_days[key]
        reference_folds = reference["overlap_folds"]
        assert len(detail["overlap_folds"]) == len(reference_folds) == 4
        for old, new in zip(reference_folds, detail["overlap_folds"], strict=True):
            assert (old["quadrant"], old["n"]) == (new["quadrant"], new["n"])
            frozen_scores = old["limited_donor_scores"]["32"]
            computed = new["limited_donor_scores"]["32"]
            if frozen_scores.keys() != computed.keys():
                raise AssertionError(f"{region}/{day}: fold methods changed")
            for name in sorted(frozen_scores):
                verify_saved(frozen_scores[name], computed[name], "fold", f"{region}/{day}/fold-{old['quadrant']}/{name}")

        offsets = geom[key]["offsets"][trial.PRIOR.geometry.PAN]
        _, truth, grid, _, _, support, *_ = area.prepare_transfer(cases[key], offsets)
        y, x = np.indices(grid[0])
        partition = 2*(y >= grid[0][0]//2) + (x >= grid[0][1]//2)
        columns, xy, qids, nir = [], [], [], []
        for fold in detail["overlap_folds"]:
            q = fold["quadrant"]
            mask = support & (partition == q)
            yy, xx = np.where(mask)
            east, north = grid[1]*(xx + .5, yy + .5)
            xy.append(np.floor(np.column_stack((east, north))/30).astype(np.int64))
            qids.append(np.full(len(yy), q, dtype=np.uint8))
            pred = fold["limited_donor_scores"]["32"]
            columns.append(np.column_stack((temporal.nirv(truth[mask]), *(pred[METHODS[c]].predicted for c in SHORT))))
            nir.append(np.column_stack((truth[mask, 1], *(pred[METHODS[c]].narrow for c in SHORT))))
        coord, values, quadrants = np.concatenate(xy), np.concatenate(columns), np.concatenate(qids)
        keys = coord[:, 0]*1_000_000 + coord[:, 1]
        assert len(np.unique(keys)) == len(keys)
        captured = np.asarray(captures, dtype=np.int32)
        assert captured.shape == (128, 3)
        arrays = {"keys": keys, "coordinates": coord, "value_30m": values,
                  "narrow_30m": np.concatenate(nir), "quadrant": quadrants, "full_receiver_grid": support,
                  "donor_quadrant_row_col": captured, "threshold": np.array(PIXELS_PER_90M_CELL),
                  "affine": np.array(tuple(grid[1])[:6]), "crs_wkt": np.array(grid[2].to_wkt())}
        row_result = {"area": region, "anchor": day, "full_n": len(values), "full_folds": len(reference_folds)}
        if frozen := all_intervals.get(key):
            other = next(d for d in frozen["dates"] if d != day)
            first, last, changed = trial.new_method.change(outgoing, endpoints[region, other], day, other, plan)
            assert changed["n_90m_cells"] == frozen["n_90m_cells"]
            assert changed["n_30m_pixels"] == frozen["n_30m_pixels"]
            if changed["scores"].keys() != frozen["scores"].keys():
                raise AssertionError(f"{region}/{day}: substitution methods changed")
            for name in sorted(changed["scores"]):
                verify_saved(frozen["scores"][name], changed["scores"][name], "interval", f"{region}/{day}/{name}")
            a, b, count = temporal.aggregate_intersection(first, last)
            aa, bb = a[:, 0], b[:, 0]
            is_late = day > other
            switch_delta = b[:, indices[1:]] - aa[:, None] if is_late else bb[:, None] - a[:, indices[1:]]
            switch_residual = switch_delta - (bb-aa)[:, None]
            anchored = b[:, indices] if is_late else a[:, indices]
            diff = anchored[:, 1:] - anchored[:, :1]
            max_error = np.max(np.abs(switch_residual - (1 if is_late else -1)*diff), axis=0)
            assert max_error.max() <= UNIT_TOL
            _, shared, _ = np.intersect1d(first["keys"], last["keys"], return_indices=True, assume_unique=True)
            cx, cy = (first["coordinates"][shared]//3).T
            _, grouping = np.unique(cx*1_000_000+cy, return_inverse=True)
            counts = np.bincount(grouping)
            keep = counts[grouping] >= PIXELS_PER_90M_CELL
            common_keys = first["keys"][shared[keep]]
            _, full_idx = np.unique(keys, return_index=True)
            location = full_idx[np.searchsorted(keys[full_idx], common_keys)]
            np.testing.assert_array_equal(keys[location], common_keys)
            eligible = counts >= PIXELS_PER_90M_CELL
            grouping = (np.cumsum(eligible)-1)[grouping[keep]]
            assert count == len(location)
            # Save the other measured endpoint as well as predictions for independent bridge replay.
            arrays.update({"common_keys": common_keys, "cell_group": grouping, "cell_counts": counts[eligible],
                           "late_anchor": np.array(is_late), "other_90m": aa if is_late else bb,
                           "anchor_90m": anchored, "switch_residual": switch_residual})
            row_result.update({"companion": other, "common_n": count, "n_90m_cells": len(anchored),
                               "latest_anchor": is_late, "max_abs_identity": dict(zip(SHORT, max_error.tolist(), strict=True))})
        name = f"{region}_{day}.npz"
        np.savez_compressed(raw/name, **arrays)
        if key == DEFAULT_FIXTURE or spec:
            (out/"anchor.npz").write_bytes((raw/name).read_bytes())
            fixture_assets = set(lock["input_sha256_by_time_and_region"][f"{region}:{day}"])
            if "companion" in row_result:
                fixture_assets.update(lock["input_sha256_by_time_and_region"][f"{region}:{row_result['companion']}"])
            # These are read by the actual predictor or used to validate its frozen configuration.
            fixture_assets.update(lock["files_sha256"])
            fixture_assets.update(str(p.relative_to(workspace)).replace(os.sep, "/")
                                  for p in (trial.OUT, trial.inputs.SCORE_LOCK, trial.inputs.quality.OUT, source))
            write_json(out/"fixture_plan.json", {"anchor": list(key), "companion_day": row_result.get("companion"),
                                                 "file_sha256": {n: digest(workspace/n) for n in sorted(fixture_assets)},
                                                 "columns": list(COLUMNS)})
        by_day.append(row_result | {"array": name, "sha256": digest(raw/name)})
        print(region, day, "verified", len(values), row_result.get("n_90m_cells", 0), flush=True)
    # Record the exact source closure observed after all predictor branches have actually run.
    code = set(trial.paths_of_executed_project_code())
    for obj in tuple(sys.modules.values()):
        name = getattr(obj, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.is_relative_to(workspace/"scripts") and path.suffix == ".py":
                code.add(path)
    code = {p.relative_to(workspace).as_posix(): digest(p) for p in sorted(code)}
    differences = [name for name in set(code) & set(plan["files_sha256"])
                   if code[name] != plan["files_sha256"][name]]
    assert not differences, differences
    receipt = {"run": "one frozen example" if spec else "all frozen scored anchors", "columns": list(COLUMNS),
               "method_ids": {name: METHODS[name] for name in SHORT}, "unit_tolerance": UNIT_TOL,
               "verification_mode": mode, "prediction_and_score_absolute_tolerance": absolute,
               "prediction_and_score_relative_tolerance": 0.0, "score_checks": scoring_checks,
               "wrapper_version": WRAPPER_VERSION, "wrapper_sha256": digest(Path(__file__)),
               "locked_score_sha256": digest(trial.OUT), "assets_verified": len(assets),
               "rows": by_day, "executed_project_sources": code, "environment": packages(),
               "wall_seconds": round(perf_counter()-t0, 3)}
    if spec:
        receipt["frozen_array_comparison"] = fixture_comparison(out, fixture_spec.parent/"anchor.npz", absolute)
    write_json(out/"PREDICTION_RECEIPT.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--mode", choices=NUMERICAL_MODES, default="reference",
                        help="Use strict reference checks, or explicit portable floating-point checks")
    args = parser.parse_args()
    run(args.workspace.resolve(), args.out.resolve(), args.fixture.resolve() if args.fixture else None, mode=args.mode)