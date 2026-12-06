"""Separate the B8A amplitude and NDVI contributions on already opened HLS pairs."""

import argparse
import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
import pandas as pd

import hls_v6_joint_band_diagnostic as ratios
import hls_v6_paired_native_statistics as legacy
import hls_v6_pan_geographic_validation as earlier
import hls_v6_pan_simple_validation as direct_trial
import hls_v6_pan_sparse_transfer as physical
import hls_v6_pareto_validation as trial
from hls_v5_bandpass import ndvi
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table
from scientific_replay import compare_scientific_result

CURRENT = "existing_ratio_with_native_brightness"
COARSE = "ordinary_30m_warp_and_pooled_calibration"
SATELLITE_RATIO = "native_ratio_with_coarse_nir_anchor"
TOTAL_BRIGHTNESS = "native_ratio_with_coarse_brightness"
EQUAL_NIR = "native_ratio_with_equal_native_and_coarse_nir"
EQUAL_BANDS = "ordinary_equal_band_average"
PURE_NIR = "native_red_with_coarse_nir"


def capture_pairs(case, archived, measured, spectral):
    pairs, references, official, published = [], [], [], []
    pool = physical.pooled_mix

    def capture_fit(*args):
        values = pool(*args)
        pairs.append(ratios.RadiometricFit(*args, values))
        return values

    def capture_score(values, truth):
        if len(official)+1 == len(pairs)//6:
            references.append(truth)
            official.append(values)
        elif len(published)+1 == len(official):
            published.append(values)
        return metrics(values, truth)

    with patch.multiple(physical, pooled_mix=capture_fit, area_stats=capture_score):
        replay = physical.assess(case, measured, spectral, guarded=False)
    if len(pairs) != 6*len(replay["folds"]) or len(references) != len(replay["folds"]):
        raise ValueError("The original fold order changed")
    for index, (raw, old) in enumerate(zip(replay["folds"], archived["overlap_folds"], strict=True)):
        if (raw["quadrant"], raw["n"], raw["donor_count"]) != (old["quadrant"], old["n"], 32):
            raise ValueError("The reopened comparison must retain the original support and calibration budget")
        yield raw["quadrant"], pairs[index*6:(index+1)*6], references[index], official[index], published[index], old


def anchored_nir(nir, vi):
    return np.column_stack((nir * (1.-vi)/(1.+vi), nir))


def method_predictions(direct, conserved, coarse):
    native, _ = ratios.estimate_ratio(direct, conserved, False)
    a, b = (np.clip(x, .00005, 1.) for x in (native, coarse.prediction))
    vi = ndvi(*a.T)
    return {CURRENT: native, COARSE: coarse.prediction, SATELLITE_RATIO: anchored_nir(b[:, 1], vi),
            TOTAL_BRIGHTNESS: ratios.with_brightness(vi, b),
            EQUAL_NIR: anchored_nir(.5*(a[:, 1]+b[:, 1]), vi), EQUAL_BANDS: .5*(a+b),
            PURE_NIR: np.column_stack((a[:, 0], b[:, 1]))}


def diagnostics(predictions, truth):
    a, b = (np.clip(predictions[n][:, 1], .00005, 1.) for n in (CURRENT, COARSE))
    residuals = np.column_stack((a-truth[:, 1], b-truth[:, 1]))
    bias = np.median(residuals, axis=0)
    anomaly = residuals-bias
    contrast = abs(a-b)
    correlation = float(np.corrcoef(residuals.T)[0, 1])
    result = {"native_nir_signed_median_residual": float(bias[0]), "coarse_nir_signed_median_residual": float(bias[1]),
              "native_nir_reference_debiased_mae": float(np.mean(abs(anomaly[:, 0]))),
              "coarse_nir_reference_debiased_mae": float(np.mean(abs(anomaly[:, 1]))),
              "nir_support_difference_mean_absolute": float(np.mean(contrast)),
              "nir_support_difference_rms": float(np.sqrt(np.mean(contrast**2))),
              "fraction_opposite_residual_sign": float(np.mean(residuals[:, 0]*residuals[:, 1]<0)),
              "paired_error_correlation": correlation if np.isfinite(correlation) else None}
    divides = contrast > np.median(contrast)
    for label, keep in (("smaller_support_difference", ~divides), ("larger_support_difference", divides)):
        if np.any(keep):
            effect = float(np.mean(abs(residuals[keep, 1])-abs(residuals[keep, 0])))
            result[label] = {"n": int(keep.sum()), "coarse_minus_native_nir_mae": effect}
    return result


def measured_fold(case, archived, directions, spectral):
    folds = []
    for block, fits, truth, official, published, old in capture_pairs(case, archived, directions, spectral):
        _, coarse, _, direct, conserved, _ = fits
        estimates = method_predictions(direct, conserved, coarse) | {"official": official, "published_red": published}
        measures = {name: metrics(v, truth) for name, v in estimates.items()}
        recorded = old["limited_donor_scores"]["32"]
        for label, frozen in ((COARSE, "ordinary_observed_warp_with_pooled_ties"), ("official", "official"),
                              ("published_red", "published_red"), (CURRENT, ratios.LINEAR)):
            if frozen in recorded:
                checked = {k: measures[label][k] for k in recorded[frozen]}
                compare_scientific_result(".json", json.dumps(recorded[frozen]).encode(), json.dumps(checked).encode())
        folds.append({"quadrant": block, "n": len(truth), "limited_donor_scores": {"32": measures},
                      "nir_diagnosis": diagnostics(estimates, truth)})
    return {"area": archived["area"], "site": archived["site"], "day": archived["day"], "overlap_folds": folds}


def dataset(label, result, inputs, alignment):
    receipts = json.loads(inputs.read_bytes())
    optical = {(i["area"], i["day"]): i for i in receipts["dates"]}
    chain = json.loads(alignment.read_bytes())["diagnostics"]
    scores = json.loads(result.read_bytes())
    if scores["freeze_sha256"] != receipts["freeze_sha256"]:
        raise ValueError("The old optical receipts do not match the reported outcome")
    spectral = pd.read_csv(earlier.REFERENCE)
    for r in scores["all_frozen_dates"]:
        if r["overlap_folds"]:
            key = r["site"], r["day"]
            case = measured_fold(optical[key], r, chain[":".join(key)], spectral)
            print(label, key, len(case["overlap_folds"]), flush=True)
            yield case | {"prior_study": label}


def descriptive_by_region(rows):
    cols = ("native_nir_signed_median_residual", "coarse_nir_signed_median_residual", "native_nir_reference_debiased_mae",
            "coarse_nir_reference_debiased_mae", "nir_support_difference_rms", "fraction_opposite_residual_sign", "paired_error_correlation")
    output = {}
    for area in sorted({r["area"] for r in rows}):
        dates = [r["overlap_folds"] for r in rows if r["area"]==area]
        result = {}
        for key in cols:
            groups = [[f["nir_diagnosis"][key] for f in day if f["nir_diagnosis"][key] is not None] for day in dates]
            means = [fmean(group) for group in groups if group]
            result[key] = fmean(means) if means else None
        output[area] = result
    return output


def summarize(rows):
    with patch.multiple(legacy, CANDIDATE=EQUAL_NIR, METRICS=legacy.METRICS+(NIRV_STATISTIC,)):
        return {"paired": legacy.robust_summary(table(rows)), "diagnostics_by_region": descriptive_by_region(rows)}


def report(key, scores):
    print(key, {m: (round(s["nir_mae"],7),round(s["ndvi_mae"],7),round(s[NIRV_STATISTIC],7))
                for m,s in scores["paired"]["mean_date_scores"].items()}, flush=True)


def run(all_open):
    new = list(dataset("pareto_v61", trial.OUT, trial.HLS, trial.ALIGNMENT))
    scores = {"v61": summarize(new)}
    report("v61", scores["v61"])
    scope = "Reopened development; observed methods and receiver-informed diagnostics are recorded separately"
    write_json(RESULTS/"PAN_BAND_ANCHOR_V61_DEVELOPMENT.json", {"role": scope, "by_study": scores, "rows": new})
    if all_open:
        previous = list(dataset("pan_earlier", earlier.OUT, earlier.HLS_INPUTS, earlier.OBSERVATIONS))
        previous.extend(dataset("pan_direct", direct_trial.OUT, direct_trial.HLS, direct_trial.ALIGNMENT))
        scores.update({"older": summarize(previous), "combined": summarize(new+previous)})
        for name in ("older", "combined"):
            report(name, scores[name])
        write_json(RESULTS/"PAN_BAND_ANCHOR_ALL_OPEN_DEVELOPMENT.json",
                   {"role": scope, "by_study": scores, "rows": new+previous})


if __name__ == "__main__":
    argument = argparse.ArgumentParser(description=__doc__)
    argument.add_argument("--all-open", action="store_true")
    run(argument.parse_args().all_open)
