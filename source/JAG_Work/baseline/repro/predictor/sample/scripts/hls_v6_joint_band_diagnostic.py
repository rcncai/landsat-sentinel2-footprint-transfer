"""Replay the frozen pixel support and test the NDVI error direction on opened data."""

from dataclasses import dataclass
import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

import hls_v6_pan_geographic_validation as south
import hls_v6_pan_simple_validation as north
import hls_v6_pan_sparse_transfer as pipeline
from hls_v5_bandpass import ndvi
from hls_v6_inputs import RESULTS, write_json
from hls_v6_paired_native_statistics import date_table


OUT = RESULTS / "PAN_JOINT_BAND_DEVELOPMENT.json"
DIRECT = north.OPERATION
CONSERVED = pipeline.PROPOSED
RATIO = "constrained_brightness_preserving_log_band_ratio"
LINEAR = "ordinary_same_inputs_robust_log_ratio_ridge"
AFFINE = "ordinary_direct_ndvi_affine"
VARIANTS = (RATIO, LINEAR, AFFINE)


@dataclass(frozen=True)
class RadiometricFit:
    source: np.ndarray
    delta: np.ndarray
    target: np.ndarray
    target_delta: np.ndarray
    labels: np.ndarray
    weight: np.ndarray
    prediction: np.ndarray


def log_ratio(bands):
    red, nir = np.clip(bands, .00005, 1.).T
    return np.log(nir) - np.log(red)


def with_brightness(vi, bands):
    brightness = np.clip(bands, .00005, 1.).sum(axis=1)
    vi = np.clip(vi, -.995, .995)
    return np.column_stack((brightness*(1-vi)*.5, brightness*(1+vi)*.5))


def robust_fit(x, y, weight, prior, lower, upper, scale):
    prior = np.asarray(prior, dtype=float)
    center = np.median(x, axis=0)
    design = np.column_stack((np.ones(len(x)), x-center))
    penalty = np.column_stack((np.zeros(len(prior)), np.eye(len(prior))))
    regularization = scale * penalty
    estimate = np.r_[np.median(y), prior]
    for _ in range(4):
        residual = y - design @ estimate
        reliable = np.sqrt(weight*np.minimum(1., scale/np.maximum(abs(residual), 1e-8)))
        inputs = np.vstack((design*reliable[:, None], regularization))
        desired = np.r_[y*reliable, scale*prior]
        estimate = lsq_linear(inputs, desired, bounds=(lower, upper)).x
    return center, estimate


def estimate_ratio(direct, conserved, constrained):
    def components(primary, alternate, delta):
        origin = log_ratio(primary)
        changed_atmosphere = log_ratio(alternate + delta) - log_ratio(alternate)
        changed_support = log_ratio(alternate) - origin
        return origin, np.column_stack((changed_atmosphere, changed_support))

    base, predictors = components(direct.source, conserved.source, conserved.delta)
    out_base, target = components(direct.target, conserved.target, conserved.target_delta)
    response = log_ratio(conserved.labels) - base
    target = np.clip(target, predictors.min(axis=0), predictors.max(axis=0))
    if constrained:
        bounds = ([-np.inf, 0., 0.], [np.inf, 1., 1.])
    else:
        bounds = (-np.inf, np.inf)
    center, result = robust_fit(predictors, response, conserved.weight, [.5, 1.], *bounds, .055)
    ratio = out_base + result[0] + (target-center) @ result[1:]
    return with_brightness(np.tanh(.5*ratio), conserved.prediction), result.tolist()


def estimate_affine(fit):
    reported = ndvi(*np.clip(fit.source, .00005, 1.).T)
    targets = ndvi(*np.clip(fit.target, .00005, 1.).T)
    response = ndvi(*fit.labels.T)-reported
    center, fitted = robust_fit(reported[:, None], response, fit.weight, [0.], -np.inf, np.inf, .015)
    return with_brightness(targets+fitted[0]+(targets-center[0])*fitted[1], fit.prediction)


def signed_decomposition(direct, conserved, actual):
    """Receiver L30 is available only for verifying the measured errors."""
    direct_red, direct_nir = np.clip(direct.prediction, .00005, 1.).T
    conserved_red, conserved_nir = np.clip(conserved.prediction, .00005, 1.).T
    ref_red, ref_nir = actual.T
    start = ndvi(direct_red, direct_nir)
    reference = ndvi(ref_red, ref_nir)
    nir_only = ndvi(direct_red, conserved_nir)
    red_only = ndvi(conserved_red, direct_nir)
    complete = ndvi(conserved_red, conserved_nir)
    start_error = abs(start-reference)
    return {
        "nir_only_gain_in_ndvi_mae": float(np.mean(start_error - abs(nir_only-reference))),
        "red_only_gain_in_ndvi_mae": float(np.mean(start_error - abs(red_only-reference))),
        "both_gain_in_ndvi_mae": float(np.mean(start_error - abs(complete-reference))),
        "nir_was_closer_fraction": float(np.mean(abs(conserved_nir-ref_nir) < abs(direct_nir-ref_nir))),
        "ndvi_was_closer_fraction": float(np.mean(abs(complete-reference) < start_error)),
        "nir_change_first_order_correct_sign_fraction": float(np.mean((nir_only-start)*(reference-start) > 0)),
        "receiver_reference_only_nir_replacement_ndvi_mae": float(np.mean(abs(ndvi(direct_red, ref_nir)-reference))),
        "receiver_reference_only_red_replacement_ndvi_mae": float(np.mean(abs(ndvi(ref_red, direct_nir)-reference))),
    }


def compare_scene(raw, frozen, directions, spectral):
    old_fit = pipeline.pooled_mix
    old_metrics = pipeline.area_stats
    calls = []
    references = []

    def fit(*args):
        prediction = old_fit(*args)
        calls.append(RadiometricFit(*args, prediction))
        return prediction

    def metrics(prediction, reference):
        if len(references) < len(calls)//6:
            references.append(reference)
        return old_metrics(prediction, reference)

    # Use the same registered receive quadrants and tie coordinates without editing frozen code.
    with patch.object(pipeline, "pooled_mix", fit), patch.object(pipeline, "area_stats", metrics):
        result = pipeline.assess(raw, directions, spectral, guarded=False)
    folds = result["folds"]
    if len(calls) != 6*len(folds) or len(references) != len(folds):
        raise AssertionError("Registered method ordering or support has changed")
    values = []
    for i, (replay, archived, reference) in enumerate(zip(folds, frozen["overlap_folds"], references, strict=True)):
        if (replay["quadrant"], replay["n"]) != (archived["quadrant"], archived["n"]):
            raise AssertionError("Development must retain the exact old scored pixel support")
        direct, conserved = calls[i*6+3:i*6+5]
        expected = dict(archived["limited_donor_scores"]["32"])
        for name, fit_record in ((DIRECT, direct), (CONSERVED, conserved)):
            checked = old_metrics(fit_record.prediction, reference)
            np.testing.assert_allclose(list(checked.values()), list(expected[name][k] for k in checked), rtol=0, atol=1e-10)
        bounded, estimated = estimate_ratio(direct, conserved, True)
        ordinary, _ = estimate_ratio(direct, conserved, False)
        for name, prediction in zip(VARIANTS, (bounded, ordinary, estimate_affine(conserved)), strict=True):
            expected[name] = old_metrics(prediction, reference)
        values.append({"quadrant": replay["quadrant"], "n": replay["n"], "limited_donor_scores": {"32": expected},
                       "independent_bands": signed_decomposition(direct, conserved, reference),
                       "bounded_ratio_coefficients": estimated})
    return {"area": frozen["area"], "site": frozen["site"], "day": frozen["day"], "overlap_folds": values}


def read_cohort(result, source, alignment, spectral):
    grades = json.loads(result.read_bytes())
    raw = {(item["area"], item["day"]): item for item in json.loads(source.read_bytes())["dates"]}
    shifts = json.loads(alignment.read_bytes())["diagnostics"]
    for row in grades["all_frozen_dates"]:
        if row["overlap_folds"]:
            key = row["site"], row["day"]
            case = compare_scene(raw[key], row, shifts[":".join(key)], spectral)
            print(key, len(case["overlap_folds"]), flush=True)
            yield case


def run():
    spectral = pd.read_csv(south.REFERENCE)
    cases = [*read_cohort(south.OUT, south.HLS_INPUTS, south.OBSERVATIONS, spectral),
             *read_cohort(north.OUT, north.HLS, north.ALIGNMENT, spectral)]
    dates = date_table(cases, 32)
    if len(dates) != 47:
        raise AssertionError("Development compares the 47 old actual dates on the original support")
    areas = sorted({r["area"] for r in dates})
    summarized = south.summarize(dates, RATIO)
    by_area = {a: south.summarize([r for r in dates if r["area"] == a], RATIO) for a in areas}
    differences = {}
    for site in areas:
        same_area = [case["overlap_folds"] for case in cases if case["area"] == site]
        columns = same_area[0][0]["independent_bands"].keys()
        differences[site] = {k: fmean(fmean(r["independent_bands"][k] for r in date) for date in same_area) for k in columns}
    result = {"role": "development only, both already opened frozen cohorts",
              "method_question": "Can joint ratio calibration exploit the measured band differences and retain physical brightness?",
              "paired_summary": summarized, "area_summary": by_area, "paired_band_diagnostics": differences,
              "cases": cases}
    write_json(OUT, result)
    print({k: round(v["ndvi_mae"], 7) for k, v in summarized["mean_date_scores"].items()}, flush=True)
    print(differences, flush=True)


if __name__ == "__main__":
    run()
