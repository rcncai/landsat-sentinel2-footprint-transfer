"""Audit what changes when the strongest frozen control omits native PAN."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
import pandas as pd

import hls_v6_band_anchor_development as anchor
import hls_v6_blend_external as trial
import hls_v6_joint_band_diagnostic as ratio
import hls_v6_paired_native_statistics as stats
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table
from hls_v6_radiometric_tie_diagnostic import pooled_mix
from scientific_replay import compare_scientific_result


OUT = RESULTS / "PAN_BLEND_NATIVE_WARP_DIAGNOSTICS.json"
SHIFTED_SUPPORT = "same_blend_shifted_conserved_only"
ZERO_SUPPORT_ALIGNED = "same_blend_unshifted_conserved_aligned_atmosphere"
SHIFTED_SUPPORT_UNALIGNED = "same_blend_shifted_conserved_unaligned_atmosphere"
SHIFTED_FEATURE_UNALIGNED = "same_blend_two_shifted_supports_unaligned_atmosphere"


def with_atmosphere(spatial, atmospheric):
    args = (spatial.source, atmospheric.delta, spatial.target, atmospheric.target_delta,
            spatial.labels, spatial.weight)
    return ratio.RadiometricFit(*args, pooled_mix(*args))


def verify_reported(observed, reported):
    compare_scientific_result(".json", json.dumps(observed).encode(), json.dumps(reported).encode())


def dates(optical, alignments, frozen, spectral):
    for row in frozen["all_frozen_dates"]:
        if not row["overlap_folds"]:
            continue
        key = row["area"], row["day"]
        directions = alignments[":".join(key)]
        folds = []
        for q, fits, truth, _, _, original in anchor.capture_pairs(optical[key], row, directions, spectral):
            before, coarse, _, direct, conserved, _ = fits
            coarse_bands = coarse.prediction.clip(.00005, 1.)

            def blend(primary, alternative):
                native, _ = ratio.estimate_ratio(primary, alternative, False)
                return .5 * (native.clip(.00005, 1.) + coarse_bands)

            unshifted_with_aligned_atmosphere = with_atmosphere(before, conserved)
            shifted_with_unaligned_atmosphere = with_atmosphere(conserved, before)
            predictions = {
                trial.CANDIDATE: blend(direct, conserved),
                trial.NO_NATIVE_PAN: blend(before, before),
                SHIFTED_SUPPORT: blend(conserved, conserved),
                ZERO_SUPPORT_ALIGNED: blend(unshifted_with_aligned_atmosphere, unshifted_with_aligned_atmosphere),
                SHIFTED_SUPPORT_UNALIGNED: blend(shifted_with_unaligned_atmosphere, shifted_with_unaligned_atmosphere),
                SHIFTED_FEATURE_UNALIGNED: blend(with_atmosphere(direct, before), shifted_with_unaligned_atmosphere),
            }
            scores = {name: metrics(predicted, truth) for name, predicted in predictions.items()}
            for name in (trial.CANDIDATE, trial.NO_NATIVE_PAN):
                verify_reported(scores[name], original["limited_donor_scores"]["32"][name])
            comparisons = {}
            for name, without, with_ in (
                ("native_support_shift_same_no_warp_atmosphere", trial.NO_NATIVE_PAN, SHIFTED_SUPPORT_UNALIGNED),
                ("native_support_shift_same_warp_atmosphere", ZERO_SUPPORT_ALIGNED, SHIFTED_SUPPORT),
                ("atmosphere_only_shift_on_zero_support", trial.NO_NATIVE_PAN, ZERO_SUPPORT_ALIGNED),
                ("atmosphere_only_shift_on_warped_support", SHIFTED_SUPPORT_UNALIGNED, SHIFTED_SUPPORT),
                ("separate_ratio_support_feature_on_warped_bands", SHIFTED_SUPPORT, trial.CANDIDATE),
            ):
                comparisons[name] = {m: scores[without][m] - scores[with_][m]
                                     for m in ("ndvi_mae", "red_mae", "nir_mae", "nirv_mae")}
            folds.append({"quadrant": q, "n": len(truth), "limited_donor_scores": {"32": scores},
                          "diagnostic_mae_reductions": comparisons})
        yield {"area": key[0], "day": key[1], "overlap_folds": folds}


def describe(records):
    first = records[0]["overlap_folds"][0]["diagnostic_mae_reductions"]
    effects = {}
    for factor, metrics_ in first.items():
        outcome = {}
        for metric in metrics_:
            values = [(r["area"], fmean(a["diagnostic_mae_reductions"][factor][metric]
                                       for a in r["overlap_folds"])) for r in records]
            areas = {a: fmean(g for s, g in values if a == s) for a in dict(values)}
            outcome[metric] = {"average": fmean(g for a, g in values),
                               "positive_dates": sum(g > 0 for a, g in values), "by_area": areas}
        effects[factor] = outcome
    return effects


def run():
    _, optical, alignment = trial.cases()
    frozen = json.loads(trial.OUT.read_bytes())
    spectral = pd.read_csv(trial.REFERENCE)
    records = list(dates(optical, alignment["measured"], frozen, spectral))
    with patch.multiple(stats, CANDIDATE=trial.NO_NATIVE_PAN, METRICS=stats.METRICS+(NIRV_STATISTIC,)):
        grouped = stats.robust_summary(table(records))
    summary = describe(records)
    write_json(OUT, {"scope": "post-unblinding diagnostic of the two already evaluated regions",
                     "source_freeze_sha256": frozen["freeze_sha256"], "dates": len(records),
                     "effects": summary, "paired_to_frozen_best": grouped, "records": records})
    print({k: {m: (round(val["average"], 7), val["positive_dates"]) for m, val in v.items()}
           for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    run()
