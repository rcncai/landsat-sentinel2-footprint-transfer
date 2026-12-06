"""Check whether measured cirrus and thermal differences protect HLS calibration."""

import json
from statistics import fmean

import numpy as np
import pandas as pd

import hls_v6_joint_sampling as joint
import hls_v6_paired_native_statistics as summaries
import hls_v6_transfer_external as previous
from hls_v5_bandpass import ndvi
from hls_v6_inputs import RESULTS, write_json
from hls_v6_multiband import read_native
from hls_v6_radiometric_tie_diagnostic import (bounded_radiometric_components, common_mix, estimates, pooled_mix,
                                               scoped_estimator)
from hls_v6_sparse_support import space_filling_indices, stable_mean
from hls_v6_within_scene_atmosphere_audit import ACQUISITIONS, source_layers


RAW_SCORE = RESULTS/"CLOUD_RELIABILITY_TIE_DEVELOPMENT.json"
OLD_STRONG = "native_pooled_radiometric_processor_mix"
PROPOSED = "native_pooled_with_coherent_atmospheric_reliability"


def residual_cloud_weight(row, optical):
    actual = source_layers(row, optical)
    layers, _, incomplete = read_native(optical)
    if incomplete or not {("l", "B09"), ("s", "B10"), ("l", "B10")} <= actual.keys():
        raise ValueError("Cloud diagnostic requires actually observed contemporaneous cirrus and thermal layers")
    cirrus = actual["l", "B09"] - actual["s", "B10"]
    temperature = actual["l", "B10"]
    index = ndvi(layers["s", "B04"], layers["s", "B8A"])
    flags = layers["s", "Fmask"]
    support = ((flags & 63) == 0) & np.isfinite(cirrus) & np.isfinite(temperature) & (index >= .45) & (index <= .9)
    if support.sum() < 100:
        return np.ones_like(index), {"context_pixels": int(support.sum())}
    vc = cirrus[support]
    scale = max(.0005, np.subtract(*np.quantile(vc, [.75, .25])))
    zcloud = np.clip((cirrus - np.median(vc))/scale, 0, 6.)
    temperatures = temperature[support]
    cuts = np.quantile(index[support], [.25, .50, .75])
    classes = np.digitize(index, cuts)
    zcold = np.zeros_like(temperature)
    for part in range(4):
        samples = temperatures[classes[support] == part]
        if len(samples) < 20:
            samples = temperatures
        temperature_scale = max(1., np.subtract(*np.quantile(samples, [.75, .25])))
        selected = classes == part
        zcold[selected] = np.clip((np.median(samples) - temperature[selected])/temperature_scale, 0, 6.)
    # A cold departure gains weight as atmospheric evidence only where the cirrus contrast rises too.
    risk = zcloud*zcold
    weight = np.where(np.isfinite(risk), np.maximum(.12, 1/(1+risk)), 1.)
    return weight, {"context_pixels": int(support.sum()),
                    "risk_weight_quantiles": np.quantile(weight[support], [.1, .25, .5, .75, .9]).tolist(),
                    "context_pixels_weight_below_half": int(np.count_nonzero((weight < .5) & support)),
                    "cirrus_difference_interquartile_range": float(scale)}


def weighted_ridge(x, y, destination, weight, base, destination_base):
    xbar = np.average(x, axis=0, weights=weight)
    ybar = np.average(y-base, axis=0, weights=weight)
    spread = np.sqrt(np.average((x-xbar)**2, weights=weight, axis=0))
    spread = np.where(spread > 1e-12, spread, 1.)
    design = (x-xbar)/spread
    response = y-base-ybar
    factor = np.sqrt(weight)[:, None]
    lhs, rhs = design*factor, response*factor
    coeff = np.linalg.solve(lhs.T@lhs + weight.sum()*.7*np.eye(x.shape[1]), lhs.T@rhs)
    return destination_base + ybar + ((destination-xbar)/spread)@coeff


def weather_estimator(weight):
    def comparison(receiver, donors, coords, donor_truth, official, physical, inputs, augmented, published, budgets):
        evaluated = estimates(receiver, donors, coords, donor_truth, official, physical, inputs, augmented,
                              published, budgets, diagnostic=False)
        out = evaluated["32"]
        k = space_filling_indices(coords, 32)
        positions = donors[k]
        label = donor_truth[k]
        d = physical[positions]-official[positions]
        delta = inputs[:, -2:] - official
        physical_quality = 1/(1+((d/[.003, .010])**2).mean(axis=1))
        w = weight[tuple(v[k] for v in coords)]
        combined = w*physical_quality
        source, target = physical[positions], physical[receiver]
        ndvi_inputs = np.column_stack((official, physical-official, delta))
        out[PROPOSED] = pooled_mix(source, delta[positions], target, delta[receiver], label, combined)
        out["native_bounded_with_coherent_atmospheric_reliability"] = bounded_radiometric_components(
            source, delta[positions], target, delta[receiver], label, combined, False, True)
        out["native_common_with_coherent_atmospheric_reliability"] = common_mix(
            source, delta[positions], target, delta[receiver], label, combined)
        out["ordinary_coherent_atmospheric_weighted_offset"] = target + stable_mean(label-source, combined)
        out["ordinary_coherent_atmospheric_weighted_ridge"] = weighted_ridge(
            ndvi_inputs[positions], label, ndvi_inputs[receiver], combined, source, target)
        return evaluated
    return comparison


def run():
    climate = {(r["area"], r["day"]): r for r in json.loads(ACQUISITIONS.read_bytes())["dates"]}
    cases = [r for r in json.loads(previous.RECEIPT.read_bytes())["dates"] if r["status"] == "ok"]
    files = pd.read_csv(previous.STUDY_BASIS)
    target = RESULTS/"cloud_reliability_diagnostic_maps"
    target.mkdir(exist_ok=True)
    output = []
    diagnostics = []
    for case in cases:
        site = case["area"], case["day"]
        weight, observed = residual_cloud_weight(climate[site], case)
        diagnostics.append({"area": site[0], "day": site[1], **observed})
        with scoped_estimator(weather_estimator(weight)):
            r = joint.score_case(case, case["wrs"], case["alternate"], case, files, True, target)
        print(*site, len(r["overlap_folds"]), observed.get("context_pixels_weight_below_half", 0), flush=True)
        output.append(r)
    days = summaries.date_table(output, 32)
    old = summaries.CANDIDATE
    try:
        summaries.CANDIDATE = PROPOSED
        cohorts = {a: summaries.robust_summary([r for r in days if r["area"] == a])
                   for a in sorted({r["area"] for r in days})}
        estimate = summaries.robust_summary(days)
    finally:
        summaries.CANDIDATE = old
    write_json(RAW_SCORE, {"scope": "post-reveal development geography; original frozen external result preserved",
                          "dates": days, "confidence_context": diagnostics, "cohorts": cohorts, "pooled": estimate})
    for method, score in sorted(estimate["mean_date_scores"].items(), key=lambda t: t[1]["ndvi_mae"]):
        print(method, score["ndvi_mae"], score["nir_mae"],
              {a: x["mean_date_scores"][method]["ndvi_mae"] for a, x in cohorts.items()}, flush=True)


if __name__ == "__main__":
    run()
