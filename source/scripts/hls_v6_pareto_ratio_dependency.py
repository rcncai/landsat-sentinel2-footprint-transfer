"""Audit the physical inputs used by the strongest already evaluated ratio control."""

import json
from unittest.mock import patch

import pandas as pd

import hls_v6_joint_band_diagnostic as ratio
import hls_v6_pan_sparse_transfer as physical
import hls_v6_pareto_validation as trial
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import metrics
from hls_v6_pareto_statistics import table
from scientific_replay import compare_scientific_result


OUT = RESULTS/"PARETO_POST_CONFIRMATION_RATIO_DEPENDENCY.json"
PHYSICAL = ratio.LINEAR
CONTROL = (
    "same_ratio_with_measured_pan_and_20m_direct_no_detail_transfer",
    "same_ratio_with_an_ordinary_30m_pan_warp",
    "same_ratio_with_conserved_30m_product_warped_after_resampling",
    "same_ratio_with_conserved_native_support_without_pan_shift",
)


def remeasure(case, archived, shift, spectral):
    saved = []
    reference = []
    original = physical.pooled_mix

    def capture_fit(*args):
        predicted = original(*args)
        saved.append(ratio.RadiometricFit(*args, predicted))
        return predicted

    def capture_reference(predicted, true):
        if len(reference)<len(saved)//6:
            reference.append(true)
        return metrics(predicted, true)

    with patch.multiple(physical, pooled_mix=capture_fit, area_stats=capture_reference):
        replayed = physical.assess(case, shift, spectral, guarded=False)
    if len(saved)!=6*len(replayed["folds"]):
        raise ValueError("Unexpected pre-existing model order")
    rows = []
    for i, (original_fold, replayed_fold, true) in enumerate(zip(archived["overlap_folds"], replayed["folds"], reference, strict=True)):
        if (original_fold["quadrant"], original_fold["n"]) != (replayed_fold["quadrant"], replayed_fold["n"]):
            raise ValueError("Post-confirmation ratios must use the frozen original evaluation support")
        unshifted, coarse, coarse_prior, direct, conserved, _ = saved[i*6:(i+1)*6]
        given = original_fold["limited_donor_scores"]["32"][PHYSICAL]
        measured, _ = ratio.estimate_ratio(direct, conserved, False)
        scores = {PHYSICAL: metrics(measured, true)}
        compare_scientific_result(".json", json.dumps(given).encode(), json.dumps(scores[PHYSICAL]).encode())
        for label, fit in zip(CONTROL, (direct, coarse, coarse_prior, unshifted), strict=True):
            prediction, _ = ratio.estimate_ratio(fit, fit, False)
            scores[label] = metrics(prediction, true)
        rows.append({"quadrant": original_fold["quadrant"], "n": original_fold["n"], "limited_donor_scores": {"32": scores}})
    return archived | {"overlap_folds": rows}


def run():
    _, originals, alignment, _ = trial.study_data()
    result = json.loads(trial.OUT.read_bytes())
    reference = pd.read_csv(trial.original.REFERENCE)
    contrasts = []
    for row in result["all_frozen_dates"]:
        if row["overlap_folds"]:
            key = row["site"], row["day"]
            contrasts.append(remeasure(originals[key], row, alignment["diagnostics"][":".join(key)], reference))
            print(key, len(row["overlap_folds"]), flush=True)
    import hls_v6_paired_native_statistics as legacy
    dates = table(contrasts)
    with patch.multiple(legacy, METRICS=legacy.METRICS+("nirv_mae",), CANDIDATE=PHYSICAL):
        compared = legacy.robust_summary(dates)
    write_json(OUT, {"scope": "new cohort already revealed; post-confirmation analysis only",
                     "original_freeze_sha256": result["freeze_sha256"], "n_dates": len(dates),
                     "paired_analysis": compared, "original_support_dates": dates})
    print(compared["mean_date_scores"], flush=True)


if __name__ == "__main__":
    run()
