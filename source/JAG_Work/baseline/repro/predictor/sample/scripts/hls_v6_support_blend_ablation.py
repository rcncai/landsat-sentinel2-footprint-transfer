"""Measure which parts of the two complementary calibrated products carry the gain."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd

import hls_v6_band_anchor_development as anchor
import hls_v6_joint_band_diagnostic as ratios
import hls_v6_paired_native_statistics as legacy
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table

OUT = RESULTS/"PAN_SUPPORT_BLEND_ABLATION.json"
CANDIDATE = anchor.EQUAL_BANDS


def replay(case, row, offsets, spectral):
    result = []
    for block, fits, truth, official, published, archived in anchor.capture_pairs(case, row, offsets, spectral):
        before, coarse, warp_after, direct, conserved, reverse = fits
        supplied = anchor.method_predictions(direct, conserved, coarse)
        basic = coarse.prediction.clip(.00005, 1.)

        def with_other_ratio(calibrated, conserved_source):
            estimate, _ = ratios.estimate_ratio(calibrated, conserved_source, False)
            return .5*(estimate.clip(.00005, 1.)+basic)

        estimates = supplied | {
            "same_blend_without_conserved_b8a_detail": with_other_ratio(direct, direct),
            "same_blend_without_native_support": with_other_ratio(coarse, coarse),
            "same_blend_without_pan_inside_native_branch": with_other_ratio(before, before),
            "same_blend_with_warp_after_native_resampling": with_other_ratio(warp_after, warp_after),
            "same_blend_with_reversed_pan_inside_native_branch": with_other_ratio(reverse, reverse),
            "same_blend_without_separate_ratio_calibration": .5*(conserved.prediction.clip(.00005,1.)+basic),
            "original_conserved": conserved.prediction,
            "official": official, "published_red": published,
        }
        scored = {name: metrics(prediction, truth) for name,prediction in estimates.items()}
        result.append({"quadrant": block, "n": len(truth), "limited_donor_scores": {"32": scored}})
    return {"area": row["area"], "site": row["site"], "day": row["day"], "overlap_folds": result}


def cases(label, result, hls, align):
    science = json.loads(result.read_bytes())
    receipt = json.loads(hls.read_bytes())
    angles = json.loads(align.read_bytes())
    if any(x["freeze_sha256"]!=science["freeze_sha256"] for x in (receipt,angles)):
        raise ValueError("The old full-sample sources must retain their registration")
    optical = {(v["area"],v["day"]):v for v in receipt["dates"]}
    spectral = pd.read_csv(anchor.earlier.REFERENCE)
    for r in science["all_frozen_dates"]:
        if r["overlap_folds"]:
            key = r["site"], r["day"]
            case = replay(optical[key], r, angles["diagnostics"][":".join(key)], spectral)
            print(label, key, len(case["overlap_folds"]), flush=True)
            yield case | {"prior_study": label}


def run():
    records = {}
    for name, source in (
        ("pareto_v61", (anchor.trial.OUT, anchor.trial.HLS, anchor.trial.ALIGNMENT)),
        ("earlier_pan", (anchor.earlier.OUT, anchor.earlier.HLS_INPUTS, anchor.earlier.OBSERVATIONS)),
        ("direct_pan", (anchor.direct_trial.OUT, anchor.direct_trial.HLS, anchor.direct_trial.ALIGNMENT)),
    ):
        records[name] = list(cases(name, *source))
    all_dates = [r for rows in records.values() for r in rows]
    summaries = {}
    for name, rows in (("all_open", all_dates), *records.items()):
        with patch.multiple(legacy, METRICS=legacy.METRICS+(NIRV_STATISTIC,), CANDIDATE=CANDIDATE):
            summaries[name] = legacy.robust_summary(table(rows))
    write_json(OUT, {"epoch": "post-confirmation development on already opened data", "candidate": CANDIDATE,
                     "summary": summaries, "rows": all_dates})
    for name, stat in summaries.items():
        print(name, stat["n_dates"], {k: round(v["nir_mae"],7) for k,v in stat["mean_date_scores"].items()}, flush=True)


if __name__ == "__main__":
    run()
