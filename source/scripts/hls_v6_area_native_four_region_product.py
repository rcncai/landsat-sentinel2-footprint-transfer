"""Recompute frozen product tables and synthesize the two distinct native geometry panels."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np

from hls_v5_products import checksum
import hls_v6_area_native_fresh_execution as fresh
import hls_v6_native_visible_product_validation as published
import hls_v6_paired_native_statistics as paired
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_NATIVE_FOUR_REGION_PRODUCT.json"
REPLAY = RESULTS / "PAN_AREA_NATIVE_MECHANISM_REPLAY.json"
WHOLE = fresh.development.WHOLE
FIXED_PLAN = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_PLAN.json"
FIXED_PLAN_SHA = "6b8bb86d21f700935dd45e9f121cc7a86905a18d161b16f9689aee42503d45d0"
SPATIAL_METRICS = published.spatial.MEASURES
TIME_METRICS = published.temporal.METRICS


def dates_from_folds(rows, controls):
    dates = []
    for row in rows:
        folds = [fold["limited_donor_scores"]["32"] for fold in row["overlap_folds"]]
        if folds:
            scores = {
                name: {metric: fmean(fold[name][metric] for fold in folds) for metric in SPATIAL_METRICS}
                for name in controls
            }
            dates.append({k: row[k] for k in ("area", "day")} | {"scores": scores})
    return dates


def verify_report(path, lock, plan_path):
    report = json.loads(path.read_bytes())
    signed = json.loads(lock.read_bytes())
    verify_source(lock, report["registration_sha256"])
    for name, digest in signed["files_sha256"].items():
        verify_source(ROOT / name, digest)
    plan = json.loads(plan_path.read_bytes())
    for field in ("source_metadata_sha256", "fmask_and_angles_original_crops_sha256", "script_and_protocol_sha256"):
        for name, digest in plan.get(field, {}).items():
            verify_source(ROOT / name, digest)
    plan["strongest_same_information_controls"] = signed["native_input_primary_controls"]
    if plan["candidate"] != signed["candidate_local_model"]:
        raise ValueError("The evaluation must use the registered candidate")

    controls = ("official", plan["candidate"], *plan["strongest_same_information_controls"])
    days = dates_from_folds(report["dates"], controls)
    assert len(days) == len({(row["area"], row["day"]) for row in days})
    for rows, metrics, saved in (
        (days, SPATIAL_METRICS, report["stable_same_day_results"]["summary"]),
        (report["intervals"], TIME_METRICS, report["actual_nirv_switch_results"]),
    ):
        for name in controls:
            for metric in metrics:
                scores = [row["scores"][name][metric] for row in rows]
                np.testing.assert_allclose(fmean(scores), saved["mean_date_scores"][name][metric], rtol=0, atol=1e-14)
                if name != plan["candidate"]:
                    differences = [score-row["scores"][plan["candidate"]][metric] for score, row in zip(scores, rows)]
                    effect = saved["contrasts_to_primary_method"][name][metric]
                    np.testing.assert_allclose(fmean(differences), effect["gain_over_control"], rtol=0, atol=1e-14)
                    assert sum(value > 0 for value in differences) == effect["n_dates_won"]
    with patch.object(published.temporal, "PRIOR_GATED", {}):
        assert published.temporal.summary(report["intervals"], plan) == report["actual_nirv_switch_results"]
    assert published.spatial.summarize(report["dates"], plan) == report["stable_same_day_results"]
    return report, days, controls


def join_scores(earlier, later, factorial, controls, key):
    joined = []
    prior = {key(row): row for row in factorial}
    assert {key(row) for row in earlier} == prior.keys()
    for row in earlier:
        new_scores = prior[key(row)]["scores"]
        np.testing.assert_allclose(list(new_scores[WHOLE].values()),
                                   [row["scores"][WHOLE][m] for m in new_scores[WHOLE]], rtol=0, atol=1e-13)
        joined.append(row | {"scores": row["scores"] | new_scores})
    joined.extend(later)
    assert len({key(row) for row in joined}) == len(joined)
    return [row | {"scores": {name: row["scores"][name] for name in controls}} for row in joined]


def analyze(rows, metrics, controls):
    with patch.multiple(paired, METRICS=metrics, CANDIDATE=WHOLE):
        result = paired.robust_summary(rows)
    values = result["mean_date_scores"]
    return result | {"strongest_same_input_per_metric": {
        m: min(controls, key=lambda name: values[name][m]) for m in metrics
    }}


def run():
    verify_source(FIXED_PLAN, FIXED_PLAN_SHA)
    old, old_days, old_controls = verify_report(published.OUT, published.LOCK, FIXED_PLAN)
    later_path = fresh.BASE / "NATIVE_PRODUCT_RESULTS.json"
    new, new_days, controls = verify_report(later_path, fresh.BASE / "NATIVE_PRODUCT_REGISTRATION.json", fresh.PLAN)
    assert set(controls)-set(old_controls) == set(fresh.FACTOR_CONTROLS.values())
    replay = json.loads(REPLAY.read_bytes())
    verify_source(published.OUT, replay["exact_source_trial_sha256"])
    extras = fresh.FACTOR_CONTROLS | {7: WHOLE}
    daily_factors = [
        day | {"scores": {name: {
            m: fmean(fold["states"][str(state)][m] for fold in day["folds"]) for m in SPATIAL_METRICS
        } for state, name in extras.items()}}
        for day in replay["same_day_factor_replays"]
    ]
    temporal_factors = [
        row | {"scores": {name: row["states"][str(state)] for state, name in extras.items()}}
        for row in replay["interval_factor_replays"]
    ]
    days = join_scores(old_days, new_days, daily_factors, controls, lambda r: (r["area"], r["day"]))
    intervals = join_scores(old["intervals"], new["intervals"], temporal_factors, controls,
                            lambda r: (r["area"], *r["dates"]))
    assert set(old["stable_same_day_results"]["summary"]["n_by_area"]).isdisjoint(
        new["stable_same_day_results"]["summary"]["n_by_area"])
    retained = [day["conserved_support"] for report in (old, new) for day in report["dates"] if day["overlap_folds"]]
    assert all(row["actual_10m_subpixels"] == 4*row["complete_20m_footprints"] for row in retained)
    challengers = [name for name in controls if name not in ("official", WHOLE)]
    result = {
        "scope": "cross-panel synthesis; first panel informed the choice of the full-area candidate",
        "frozen_panel_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in (published.OUT, later_path, REPLAY)},
        "candidate": WHOLE,
        "n_common_same_input_controls": len(challengers),
        "fresh_verdict_reproduced": new["stable_same_day_results"]["checks"],
        "fresh_temporal_verdict_reproduced": new["actual_nirv_switch_results"]["stable_mae_improvement"],
        "n_switch_90m_cell_intervals": sum(row["n_90m_cells"] for row in intervals),
        "conserved_complete_20m_cells": sum(row["complete_20m_footprints"] for row in retained),
        "maximum_20m_recombined_mean_error": max(row["max_20m_recombined_mean_error"] for row in retained),
        "same_day": analyze(days, SPATIAL_METRICS, challengers),
        "actual_nirv_switch": analyze(intervals, TIME_METRICS, challengers),
    }
    write_json(OUT, result)
    print(OUT.name, len(days), len(intervals), len(challengers), flush=True)


if __name__ == "__main__":
    run()
