"""Isolate the source of the equal-area product average's error reduction."""

from itertools import permutations
from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_external as registered
import hls_v6_area_temporal_headroom as source
import hls_v6_blend_area_footprint as area
import hls_v6_blend_product as fit
import hls_v6_paired_native_statistics as paired
from hls_v6_inputs import RESULTS, write_json
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table


OUT = RESULTS / "PAN_AREA_AVERAGE_ATTRIBUTION.json"
FACTORS = ("native_pan_registration", "sampling_of_atmospheric_difference", "separate_direct_band_log_ratio")
AVERAGE = "average_of_original_area_variants"
SCORED = ("nir_mae", "red_mae", "ndvi_mae", NIRV_STATISTIC)
CONTROLS = {m: "average_at_" + str(m) for m in range(1, 7)}


def all_products(aligned, unaligned, receiver, labels, ties, weights):
    """Recreate each of both area formulations while crossing the three switches."""
    native_fixed, direct_fixed, atmosphere_fixed = unaligned
    native_moved, direct_moved, atmosphere_moved, coarse = aligned
    coarse_fit = fit.fit(coarse, atmosphere_moved, ties, receiver, labels, weights)
    coarse_prediction = coarse_fit.prediction.clip(.00005, 1.)
    products = {}
    for k, (native, direct) in enumerate(((native_fixed, direct_fixed), (native_moved, direct_moved))):
        for j, atmosphere in enumerate((atmosphere_fixed, atmosphere_moved)):
            conserved = fit.fit(native, atmosphere, ties, receiver, labels, weights)
            native_band = fit.fit(direct, atmosphere, ties, receiver, labels, weights)
            index = k + 2*j
            native_prediction = estimate_ratio(conserved, conserved, False)[0].clip(.00005, 1.)
            products[index] = .5*(native_prediction + coarse_prediction)
            products[index+4] = fit.predict(native_band, conserved, coarse_fit)
    return products


def partition(measurements):
    """Average marginal MAE changes of the three fixed factors over every order."""
    scores = {name: np.zeros(3) for name in SCORED}
    for order in permutations(range(3)):
        current = 0
        for factor in order:
            advanced = current | (1 << factor)
            for name in scores:
                scores[name][factor] += measurements[current][name] - measurements[advanced][name]
            current = advanced
    output = {m: dict(zip(FACTORS, a/6., strict=True)) for m, a in scores.items()}
    for name, v in output.items():
        np.testing.assert_allclose(sum(v.values()), measurements[0][name]-measurements[7][name], atol=1e-14, rtol=0.)
    return output


def optimal_fraction(first, second, observed, weights):
    change = second-first
    chosen = change != 0.
    if not chosen.any():
        return .5
    positions = (observed[chosen]-first[chosen])/change[chosen]
    effect = abs(change[chosen])*weights[chosen]
    order = np.argsort(positions)
    accum = np.cumsum(effect[order])
    idx = np.searchsorted(accum,.5*accum[-1])
    return float(np.clip(positions[order[idx]],0.,1.))


def inspect_errors(a, b, y):
    start, finish = a[:, 1]-y[:, 1], b[:, 1]-y[:, 1]
    mean_error = .5*(start+finish)
    absolute = np.abs(np.column_stack((start,finish)))
    opposite = start*finish < 0
    reduction = np.mean(np.where(opposite, absolute.min(axis=1),0.))
    np.testing.assert_allclose(absolute.mean()-np.mean(abs(mean_error)), reduction, atol=1e-14,rtol=0.)
    best = np.clip(y[:, 1], np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1]))
    rho = np.corrcoef(start,finish)[0, 1] if min(np.std(start),np.std(finish))>0. else None
    return {
        "signed_error_correlation": None if rho is None else float(rho),
        "opposite_signed_errors_fraction": float(opposite.mean()),
        "average_error_reduction_from_opposite_signs": float(reduction),
        "reference_only_unconstrained_pixelwise_fraction_gain_over_equal_average": float(
            np.mean(abs(mean_error)-abs(best-y[:,1]))),
    }


def replay_products(case, row, directions):
    raw, truth, frame, unshifted, _, real, geometry, d0, native0, direct0, moved = area.prepare_transfer(case, directions)
    yy, xx = np.indices(frame[0])
    quadrant = 2*(yy>=frame[0][0]//2)+(xx>=frame[0][1]//2)
    for original in row["overlap_folds"]:
        q = original["quadrant"]
        here = quadrant==q
        receiver = here & real
        outside = real & (ndimage.distance_transform_edt(~here,sampling=30.)>=600.)
        available = fit.thin(outside,8)
        selected = fit.space_filling_indices(available,32)
        ties = tuple(v[selected] for v in available)
        weight = 1./(1.+(((unshifted[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        _, _, coarse, dm = geometry[q//2]
        native_moved, direct_moved = moved[q//2]
        outputs = all_products((native_moved, direct_moved, dm, coarse), (native0, direct0, d0),
                               receiver, truth[ties], ties, weight)
        y = truth[receiver]
        if len(y)!=original["n"]:
            raise ValueError("The same factors must use the original scoring support")
        yield original, receiver, outputs, y, frame


def evaluate(case, row, directions):
    results, errors = [], []
    for original, _, outputs, y, _ in replay_products(case, row, directions):
        a, b = outputs[0],outputs[7]
        stored = original["limited_donor_scores"]["32"]
        modified = {v:metrics(.5*(a+o),y) for v,o in outputs.items()}
        registered.recompare(stored[area.AREA_NO_WARP], modified[0])
        registered.recompare(stored[area.AREA_MEASURED], metrics(b,y))
        second = metrics(b,y)
        result = {"quadrant": original["quadrant"], "n":len(y),
                  "limited_donor_scores": {"32": {area.AREA_NO_WARP:modified[0], area.AREA_MEASURED:second,
                      AVERAGE:modified[7]} | {name:modified[i] for i,name in CONTROLS.items()}},
                  "weighted_equal_symptoms": inspect_errors(a,b,y),
                  "allocation_of_mae_relative_to_unwarped": partition(modified)}
        results.append(result)
        errors.append((a[:,1],b[:,1],y[:,1]))
    weight=np.concatenate([np.full(len(y),1./len(y)) for _,_,y in errors])
    full_a,full_b,full_y = map(np.concatenate,zip(*errors,strict=True))
    fraction = optimal_fraction(full_a,full_b,full_y,weight)
    gain = fmean(float(np.mean(abs(.5*(a+b)-y)-abs(a+fraction*(b-a)-y))) for a,b,y in errors)
    return {k:row[k] for k in ("site","area","day")} | {
        "overlap_folds": results,
        "reference_only_best_scene_constant_weight":fraction,
        "reference_only_best_scene_constant_weight_gain":gain,
    }


def summarize(records):
    dates = table(records)
    with patch.multiple(paired, CANDIDATE=AVERAGE, METRICS=paired.METRICS+(NIRV_STATISTIC,)):
        summary = paired.robust_summary(dates)
    allocation = {
        metric:{factor:fmean(fmean(v["allocation_of_mae_relative_to_unwarped"][metric][factor]
                                   for v in r["overlap_folds"]) for r in records)
                for factor in FACTORS} for metric in SCORED
    }
    keys = records[0]["overlap_folds"][0]["weighted_equal_symptoms"]
    evidence = {}
    for name in keys:
        days = [[v["weighted_equal_symptoms"][name] for v in r["overlap_folds"]
                 if v["weighted_equal_symptoms"][name] is not None] for r in records]
        evidence[name] = fmean(fmean(values) for values in days if values)
    return summary | {"error_cancellation": evidence,
                      "average_attributed_mae_gain_vs_unwarped":allocation,
                      "mean_best_reference_only_constant_weight_gain": fmean(
                          d["reference_only_best_scene_constant_weight_gain"] for d in records),
                      "days_reference_prefers_asymmetric_weight": sum(
                          r["reference_only_best_scene_constant_weight_gain"]>1e-10 for r in records)}


def run():
    records, digests, external = [], {}, []
    for panel, digest, cases, geom, rows in source.panels():
        for r in rows:
            if not r["overlap_folds"]:
                continue
            tag = r["site"],r["day"]
            scored = evaluate(cases[tag],r,geom["measured"][":".join(tag)])
            records.append(scored)
            if panel != "iowa_lublin":
                external.append(scored)
        print(panel,len(records),flush=True)
        digests[panel] = digest
    full, pooled = summarize(records), summarize(external)
    write_json(OUT, {"scope":"counterfactual attribution in three already opened HLS panels",
                     "receiver_reference_used_for_scoring_and_diagnostic_bounds_only": True,
                     "calibration_donor_budget":32,
                     "factor_order_low_to_high_binary_place": FACTORS,
                     "source_freeze_sha256":digests,
                     "full_open_panels":full,
                     "reopened_two_area_validation_panels":pooled,
                     "records":records})
    for s in (full,pooled):
        print(s["n_dates"],s["average_attributed_mae_gain_vs_unwarped"],s["error_cancellation"],
              s["mean_best_reference_only_constant_weight_gain"],flush=True)


if __name__ == "__main__":
    run()
