"""Decompose the dated NIRv product error on the actual common Landsat/Sentinel support."""

import json
from datetime import date
from statistics import fmean
from unittest.mock import patch

import numpy as np

import hls_v6_area_external as original
import hls_v6_area_nirv_intervals as temporal
import hls_v6_area_pan_registered as recent
import hls_v6_area_pan_sparse as historical
import hls_v6_blend_area_footprint as footprint
import hls_v6_blend_external as route
import hls_v6_paired_native_statistics as statistics
from hls_v5_bandpass import ndvi
from hls_v6_area_residual_headroom import recorded_arrays
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import RESULTS, write_json


OUT = RESULTS / "PAN_AREA_TEMPORAL_ERROR_HEADROOM.json"
METHODS = ("official", "frozen_area", "native_pan_area", "area_equal_average")
DIMS = 3


def panels():
    locked, cases, geom, rows = historical.records_older()
    yield "iowa_lublin", locked, cases, geom, rows
    locked, cases, geom, rows = historical.records_new()
    yield "tokachi_sacramento", locked, cases, geom, rows
    with recent.settings(), original.alternate_paths():
        _, cases, geom = route.cases()
    result = json.loads(recent.OUT.read_bytes())
    yield "vercelli_manitoba", result["freeze_sha256"], cases, geom, result["dates"]


def scene(case, row, shifts):
    prepared = []
    compose = footprint.prepare_transfer

    def retain(*args):
        result = compose(*args)
        prepared.append(result)
        return result

    records = []
    with patch.object(footprint, "prepare_transfer", retain):
        for _, keep, variants, truth in recorded_arrays(case, row, shifts):
            selected = variants[footprint.AREA_NO_WARP]
            shifted = variants[footprint.AREA_MEASURED]
            raw = prepared[0][0][keep]
            bands = np.stack((truth, raw, selected, shifted, .5 * (selected + shifted)), axis=1)
            y, x = np.where(keep)
            indices = np.column_stack((y, x))
            _, frame, crs = prepared[0][2]
            x, y = frame * (x + .5, y + .5)
            cols = np.floor(x / 30).astype(np.int64)
            rows = np.floor(y / 30).astype(np.int64)
            records.append((cols * 1_000_000 + rows, np.column_stack((cols, rows)), bands, indices))
    keys, xy, bands, indices = (np.concatenate([r[i] for r in records]) for i in range(4))
    order = np.argsort(keys)
    if len(np.unique(keys)) != len(keys):
        raise ValueError("A region-date has duplicate scoring pixels")
    return {"keys": keys[order], "xy": xy[order], "bands": bands[order], "indices": indices[order], "crs": crs.to_wkt(),
            "area": row["area"], "day": row["day"], "native_wrs_epsg": case["wrs"]["native_wrs_epsg"],
            "native_wrs_transform": case["wrs"]["native_wrs_transform"],
            "platforms": [case["landsat_platform"], case["sentinel_platform"]]}


def error_blocks(bands):
    nir = bands[..., 1]
    vi = ndvi(bands[..., 0], nir)
    value = vi * nir
    against_nir = (nir[:, 1:] - nir[:, :1]) * .5 * (vi[:, 1:] + vi[:, :1])
    against_vi = (vi[:, 1:] - vi[:, :1]) * .5 * (nir[:, 1:] + nir[:, :1])
    np.testing.assert_allclose(against_nir + against_vi, value[:, 1:] - value[:, :1], atol=1e-13, rtol=0)
    return np.concatenate((value, against_nir, against_vi), axis=1)


def aggregate(before, after):
    if before["crs"] != after["crs"] and not same_projected_mapping(before["crs"], after["crs"]):
        return None
    _, first, second = np.intersect1d(before["keys"], after["keys"], assume_unique=True, return_indices=True)
    x, y = (before["xy"][first] // 3).T
    groups, key = np.unique(x * 1_000_000 + y, return_inverse=True)
    counts = np.bincount(key)
    keep = counts >= temporal.PIXELS_PER_90M_CELL
    if not keep.any():
        return None
    averages = [np.column_stack([np.bincount(key, weights=v)[keep] / counts[keep]
                                 for v in error_blocks(row["bands"][order]).T])
                for row, order in ((before, first), (after, second))]
    return *averages, groups[keep], int(counts[keep].sum())


def sq(v):
    return float(np.mean(v * v))


def disjoint_pairs(items):
    output, used = [], set()
    for r in sorted(items, key=lambda v: (v["gap_days"], v["dates"], v["area"])):
        keys = {(r["area"], day) for day in r["dates"]}
        if not used.intersection(keys):
            used.update(keys)
            output.append(r)
    return output


def change_errors(before, after, shared):
    a, b, spatial_cells, common = shared
    truth = b[:, 0] - a[:, 0]
    size = len(METHODS)
    dates = [before["day"], after["day"]]
    scores = {}
    for i, method in enumerate(METHODS, 1):
        first, second = a[:, i] - a[:, 0], b[:, i] - b[:, 0]
        n, v = b[:, size + i] - a[:, size + i], b[:, 2 * size + i] - a[:, 2 * size + i]
        failed = second - first
        np.testing.assert_allclose(n + v, failed, atol=1e-13, rtol=0)
        median = float(np.median(failed))
        first_mean, second_mean = first.mean(), second.mean()
        fluctuation = float(np.mean((first-first_mean)*(second-second_mean)))
        square_endpoint = sq(first) + sq(second)
        correlation = fluctuation / np.sqrt(np.var(first) * np.var(second)) if min(np.var(first), np.var(second)) > 0 else 0.
        diagnostics = {
            "endpoint_rmse": [float(np.sqrt(sq(x))) for x in (first, second)],
            "endpoint_mean_residual": [float(first_mean), float(second_mean)],
            "endpoint_error_correlation": float(correlation),
            "endpoint_squared_error_sum": square_endpoint,
            "removed_by_cross_epoch_residual_covariance": float(2. * fluctuation),
            "removed_by_cross_epoch_mean_residual_product": float(2. * first_mean * second_mean),
            "change_mse": sq(failed),
            "nir_component_mse": sq(n),
            "ndvi_component_mse": sq(v),
            "nir_ndvi_interaction": float(2 * np.mean(n * v)),
            "reference_informed_remove_uniform_bias_mae": float(np.mean(abs(failed-median))),
            "reference_informed_change_nir_component_zero_mae": float(np.mean(abs(v))),
            "reference_informed_change_ndvi_component_zero_mae": float(np.mean(abs(n))),
        }
        np.testing.assert_allclose(square_endpoint - diagnostics["removed_by_cross_epoch_residual_covariance"] -
                                   diagnostics["removed_by_cross_epoch_mean_residual_product"], diagnostics["change_mse"], atol=1e-13)
        first_switch = temporal.values_change(truth-first, truth)
        second_switch = temporal.values_change(truth+second, truth)
        mixed = {name:.5*(first_switch[name]+second_switch[name]) for name in first_switch}
        scores[method] = temporal.values_change(truth + failed, truth) | diagnostics | {
            "switch_when_earlier_date_is_sentinel":first_switch,
            "switch_when_later_date_is_sentinel":second_switch,
            "equal_sensor_switch_direction":mixed,
        }
    return {"area": before["area"], "dates": dates, "gap_days": (date.fromisoformat(dates[1])-date.fromisoformat(dates[0])).days,
            "matched_90m_cells": len(spatial_cells), "matched_30m_pixels": common,
            "median_observed_l30_change_magnitude": float(np.median(abs(truth))),
            "native_landsat_same_grid_family": before["native_wrs_epsg"] == after["native_wrs_epsg"],
            "native_landsat_transform": [before["native_wrs_transform"], after["native_wrs_transform"]],
            "satellites": [before["platforms"], after["platforms"]], "estimates": scores}


def collect_intervals(by_area):
    comparisons, excluded = [], []
    for area, observations in by_area.items():
        ordered = sorted(observations, key=lambda r: r["day"])
        for a, b in zip(ordered, ordered[1:]):
            day1, day2 = (date.fromisoformat(s["day"]) for s in (a, b))
            if day1.year != day2.year or (day2-day1).days > temporal.MAXIMUM_GAP:
                continue
            pair = aggregate(a, b)
            if pair is None:
                excluded.append([area, a["day"], b["day"]])
                continue
            comparisons.append(change_errors(a, b, pair))
    return comparisons, excluded


def summary(regions):
    if not regions:
        return {"count": 0}
    means = {method: {name: fmean(r["estimates"][method][name] for r in regions)
                      for name, v in regions[0]["estimates"][method].items() if isinstance(v, (int, float))}
             for method in METHODS}
    return {"count": len(regions), "n_cell_intervals": sum(r["matched_90m_cells"] for r in regions),
            "mean_interval_scores": means}


def paired_switch_statistics(pairs, mode):
    metrics = ("mae","direction_disagreement_fraction")
    source = []
    for r in pairs:
        scores = {name:{m:entry[m] for m in metrics} if mode is None else entry[mode]
                  for name, entry in r["estimates"].items()}
        source.append({"area":r["area"],"scores":scores})
    with patch.multiple(statistics,CANDIDATE="frozen_area",METRICS=metrics):
        return statistics.robust_summary(source)


def run():
    gathered, history = {}, {}
    for title, sha, cases, geom, rows in panels():
        good = [r for r in rows if r["overlap_folds"]]
        history[title] = {"freeze_sha256": sha, "scored_region_dates": len(good)}
        for r in good:
            k = (r["site"], r["day"])
            gathered.setdefault(r["area"], []).append(scene(cases[k], r, geom["measured"][":".join(k)]))
        print(title, len(good), flush=True)
    all_pairs, excluded = collect_intervals(gathered)
    independent = disjoint_pairs(all_pairs)
    prior = json.loads(temporal.OUT.read_bytes())
    focus = {(r["area"], *r["dates"]): r for r in all_pairs}
    for key in prior["disjoint_source_keys"]:
        actual = focus[tuple(key)]
        expected = next(r for r in prior["all_pair_observations"] if [r["area"], *r["dates"]] == key)
        for name in ("official", "frozen_area"):
            original.recompare(actual["estimates"][name]["mae"], expected["effects"][name]["both_dates_sentinel"]["mae"])
        if actual["matched_90m_cells"] != expected["n_shared_90m_cells"]:
            raise ValueError("Previously recorded temporal support changed")
    output = {"scope": "descriptive reopened product data; reference-informed results are error headroom only",
              "source_panels": history, "chronological_intervals": all_pairs, "unsupported_pairs": excluded,
              "disjoint_keys": [[r["area"], *r["dates"]] for r in independent],
              "all": summary(all_pairs), "nonoverlapping": summary(independent),
              "repeated_as_sentinel_only": paired_switch_statistics(independent,None),
              "alternating_landsat_and_sentinel": paired_switch_statistics(independent,"equal_sensor_switch_direction"),
              "one_sentinel_endpoint_stats_by_region": {a: paired_switch_statistics([r for r in independent if r["area"]==a],
                                                                                    "equal_sensor_switch_direction")
                                                        for a in gathered},
              "focused_original_panel": summary([focus[tuple(k)] for k in prior["disjoint_source_keys"]]),
              "nonoverlapping_by_region": {a: summary([r for r in independent if r["area"] == a]) for a in gathered}}
    write_json(OUT, output)
    for k in ("all", "nonoverlapping", "focused_original_panel"):
        print(k, output[k]["count"], {m: round(r["mae"], 8) for m, r in output[k]["mean_interval_scores"].items()}, flush=True)


if __name__ == "__main__":
    run()
