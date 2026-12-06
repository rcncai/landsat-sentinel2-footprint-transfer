"""Measure low-dimensional residual transfer after physical HLS grid matching."""

from contextlib import contextmanager
import json
from statistics import fmean

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

import hls_v6_joint_sampling as joint
import hls_v6_paired_native_statistics as stats
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_native_external import RECEIPTS
from hls_v6_sparse_support import estimate_supports, space_filling_indices, stable_mean


OUT = RESULTS / "native_radiometric_tie_diagnostic.json"
CANDIDATE = "native_information_design_common_processor_mix"
ACTIVE_CONTROLS = ("support_prior_with_reliability_weighted_offsets", "ordinary_ridge_same_native_info",
                   "ordinary_learned_native_grid_scaling", "ordinary_kernel_same_native_info",
                   "native_support_prior_then_same_ridge")
MIXTURE_CONTROLS = ("native_sen2cor_only_with_robust_ties", "native_unconstrained_processor_mix",
                    "ordinary_bounded_processor_mix_without_native_sampling",
                    "native_tuned_common_processor_blend", "native_bounded_independent_processor_mix",
                    "native_pooled_radiometric_processor_mix", "native_information_design_bounded_processor_mix",
                    "native_information_design_pooled_processor_mix",
                    *(f"information_design_{name}" for name in ACTIVE_CONTROLS))


def offset_on_scale(source, labels, target, weights, powers):
    """Estimate offsets in additive, fractional, or mixed reflectance coordinates."""
    source = np.clip(source, 1e-4, None)
    target = np.clip(target, 1e-4, None)
    return target + target ** powers * stable_mean((labels-source) / source ** powers, weights)


def ndvi_weighted_offset(source, labels, target, reliability):
    # First-order change in the decision variable with each reflectance component.
    derivative = 2 * source[:, ::-1] / np.maximum(source.sum(axis=1, keepdims=True), .02) ** 2
    derivative /= np.maximum(np.median(derivative, axis=0), 1e-4)
    residual = labels-source
    center = np.median(residual, axis=0)
    scale = np.maximum(np.median(abs(residual-center), axis=0), [.0015, .003])
    bounded_weight = np.minimum(1, 2.5*scale/(abs(residual-center)+1e-9))
    weight = reliability[:, None]*np.clip(derivative, .2, 5)*bounded_weight
    return target + (weight*residual).sum(axis=0)/weight.sum(axis=0)


def bounded_radiometric_components(source, alternate_difference, target, target_alternate, labels,
                                  reliability, use_gain, use_mixture, *, mixing_interval=(0., 1.)):
    result = np.empty_like(target)
    for i, scale in enumerate((.003, .010)):
        y = labels[:, i] - source[:, i]
        x = source[:, i]
        p = target[:, i]
        origin = float(np.median(x))
        d = alternate_difference[:, i]
        d0 = float(np.median(d))
        columns = [np.ones(len(x))]
        predictions = [np.ones(len(p))]
        bounds = [(-.15, .15)]
        penalties = [0.]
        if use_gain:
            columns.append(x-origin)
            predictions.append(np.clip(p, x.min(), x.max())-origin)
            bounds.append((-.25, .25))
            penalties.append(scale/.25)
        if use_mixture:
            columns.append(d-d0)
            predictions.append(np.clip(target_alternate[:, i], d.min(), d.max())-d0)
            bounds.append(mixing_interval)
            penalties.append(scale)
        design = np.column_stack(columns)
        error = y - np.median(y)
        for _ in range(4):
            weight = np.sqrt(reliability * np.minimum(1, 2.5*scale/np.maximum(abs(error), 1e-8)))
            augmented_x = np.vstack((design*weight[:, None], np.diag(penalties)))
            augmented_y = np.r_[y*weight, np.zeros(len(penalties))]
            coefs = lsq_linear(augmented_x, augmented_y, bounds=np.array(bounds).T).x
            error = y - design@coefs
        result[:, i] = target[:, i] + np.column_stack(predictions)@coefs
    return result


def common_mix(source, delta, target, target_delta, labels, reliability):
    folds = np.arange(len(labels)) % 4

    def correction(alpha, p, d, w, y, dest, dest_d):
        return dest + alpha*dest_d + stable_mean(y - p - alpha*d, w)

    def test(alpha):
        errors = []
        for f in range(4):
            training, validation = folds != f, folds == f
            pred = correction(alpha, source[training], delta[training], reliability[training], labels[training],
                              source[validation], delta[validation])
            errors.append(joint.metrics(pred, labels[validation])["ndvi_mae"])
        return fmean(errors)

    alpha = min((0., .25, .50, .75, 1.), key=test)
    return correction(alpha, source, delta, reliability, labels, target, target_delta)


def pooled_radiometric_fit(source, delta, labels, reliability, pool):
    n = len(labels)
    instrument_noise = np.array([.003, .010])
    center = np.median(delta, axis=0)
    features = (delta - center) / instrument_noise
    residual = ((labels - source)/instrument_noise).ravel()
    design = np.zeros((2*n, 4))
    for band in (0, 1):
        design[band::2, band] = 1
        design[band::2, band+2] = features[:, band]
    regularization = np.array([[0., 0., 1., 0.], [0., 0., 0., 1.], [0., 0., pool, -pool]])
    error = residual - np.tile(np.median(residual.reshape(n, 2), axis=0), n)
    lower = [-50., -15., 0., 0.]
    upper = [50., 15., 1., 1.]
    for _ in range(4):
        weight = np.sqrt(np.repeat(reliability, 2) * np.minimum(1, 2.5/np.maximum(abs(error), 1e-8)))
        basis = np.vstack((design*weight[:, None], regularization))
        response = np.r_[residual*weight, np.zeros(len(regularization))]
        coef = lsq_linear(basis, response, bounds=(lower, upper)).x
        error = residual - design@coef
    return center, coef[:2]*instrument_noise, coef[2:]


def pooled_mix(source, delta, target, target_delta, labels, reliability):
    folds = np.arange(len(labels)) % 4

    def scored(pool):
        values = []
        for f in range(4):
            keep, held = folds != f, folds == f
            center, offset, slope = pooled_radiometric_fit(source[keep], delta[keep], labels[keep], reliability[keep], pool)
            constrained = np.clip(delta[held], delta[keep].min(axis=0), delta[keep].max(axis=0))
            pred = source[held] + offset + slope*(constrained - center)
            values.append(joint.metrics(pred, labels[held])["ndvi_mae"])
        return fmean(values)

    pool = min((.0, .5, 1.5, 4.), key=scored)
    center, offset, slope = pooled_radiometric_fit(source, delta, labels, reliability, pool)
    clipping = np.clip(target_delta, delta.min(axis=0), delta.max(axis=0))
    return target + offset + (clipping - center)*slope


def physically_informative_donors(coordinates, disagreement, physical_shift, count):
    xy = np.array(coordinates).T.astype(float)
    delta = np.clip((disagreement-np.median(disagreement, axis=0)) / [.003, .010], -3., 3.)
    columns = np.column_stack((np.ones(len(xy)), delta))
    reliability = 1. / (1 + ((physical_shift / [.003, .010])**2).mean(axis=1))
    selected = list(space_filling_indices(coordinates, min(count, 8)))
    unchosen = np.ones(len(xy), dtype=bool)
    unchosen[selected] = False
    distance = np.min(((xy[:, None] - xy[selected][None])**2).sum(axis=2), axis=1)
    weighted = columns * np.sqrt(reliability[:, None])
    information = np.eye(columns.shape[1]) + weighted[selected].T @ weighted[selected]
    while len(selected) < count:
        leverage = (np.linalg.solve(information, weighted.T).T*weighted).sum(axis=1)
        spatial = np.minimum(1., np.sqrt(distance)/8)
        next_index = int(np.argmax(np.where(unchosen, np.log1p(leverage)*spatial, -1)))
        selected.append(next_index)
        unchosen[next_index] = False
        information += np.outer(weighted[next_index], weighted[next_index])
        distance = np.minimum(distance, ((xy - xy[next_index])**2).sum(axis=1))
    return np.array(selected)


def estimates(receiver, donors, coordinates, donor_truth, official, physical, inputs, augmented, published,
              budgets=(8, 16, 32), *, diagnostic=True):
    out = estimate_supports(receiver, donors, coordinates, donor_truth, official, physical, inputs, augmented,
                            published, budgets)
    if "32" not in out:
        return out
    choices = out["32"]
    chosen = space_filling_indices(coordinates, 32)
    donor = donors[chosen]
    labels = donor_truth[chosen]
    d = physical[donor] - official[donor]
    reliability = 1 / (1+((d/[.003, .010])**2).mean(axis=1))
    s = physical[donor]
    t = physical[receiver]
    mismatch = inputs[:, -2:]-official
    choices.update({
        "native_bounded_independent_processor_mix": bounded_radiometric_components(
            s, mismatch[donor], t, mismatch[receiver], labels, reliability, False, True),
        "native_sen2cor_only_with_robust_ties": t + mismatch[receiver] + stable_mean(labels-s-mismatch[donor], reliability),
        "native_unconstrained_processor_mix": bounded_radiometric_components(
            s, mismatch[donor], t, mismatch[receiver], labels, reliability, False, True, mixing_interval=(-np.inf, np.inf)),
        "ordinary_bounded_processor_mix_without_native_sampling": bounded_radiometric_components(
            official[donor], mismatch[donor], official[receiver], mismatch[receiver], labels, reliability, False, True),
        "native_tuned_common_processor_blend": common_mix(s, mismatch[donor], t, mismatch[receiver], labels, reliability),
    })
    active = physically_informative_donors(coordinates, mismatch[donors], physical[donors]-official[donors], 32)
    active_pixels = donors[active]
    active_truth, active_base, active_mix = donor_truth[active], physical[active_pixels], mismatch[active_pixels]
    active_weight = 1 / (1+(((active_base-official[active_pixels])/[.003, .010])**2).mean(axis=1))
    choices.update({
        "native_pooled_radiometric_processor_mix": pooled_mix(
            s, mismatch[donor], t, mismatch[receiver], labels, reliability),
        "native_information_design_bounded_processor_mix": bounded_radiometric_components(
            active_base, active_mix, t, mismatch[receiver], active_truth, active_weight, False, True),
        "native_information_design_pooled_processor_mix": pooled_mix(
            active_base, active_mix, t, mismatch[receiver], active_truth, active_weight),
        CANDIDATE: common_mix(active_base, active_mix, t, mismatch[receiver], active_truth, active_weight),
    })
    active_coords = tuple(v[active] for v in coordinates)
    active_comparators = estimate_supports(receiver, active_pixels, active_coords, active_truth, official, physical,
                                          inputs, augmented, published, (32,))["32"]
    choices.update({f"information_design_{name}": active_comparators[name] for name in ACTIVE_CONTROLS})
    if not diagnostic:
        return out
    choices.update({
        "native_hybrid_red_path_nir_transmission": offset_on_scale(s, labels, t, reliability, [0., 1.]),
        "native_fractional_transmission_ties": offset_on_scale(s, labels, t, reliability, [1., 1.]),
        "native_ndvi_jacobian_path_offsets": ndvi_weighted_offset(s, labels, t, reliability),
        "native_bounded_brightness_gain": bounded_radiometric_components(
            s, mismatch[donor], t, mismatch[receiver], labels, reliability, True, False),
        "native_bounded_joint_radiometric_response": bounded_radiometric_components(
            s, mismatch[donor], t, mismatch[receiver], labels, reliability, True, True),
        "ordinary_bounded_joint_radiometric_response": bounded_radiometric_components(
            official[donor], mismatch[donor], official[receiver], mismatch[receiver],
            labels, reliability, True, True),
    })
    return out


@contextmanager
def scoped_estimator(function):
    original = joint.estimate_supports
    joint.estimate_supports = function
    try:
        yield
    finally:
        joint.estimate_supports = original


def read_cases():
    native = {(p["area"], p["day"]): p for p in joint.scene_inputs()}
    paired = {(m["area"], m["day"]): m for m in json.loads(
        (RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]}
    for e in json.loads(joint.EXPANDED.read_bytes())["dates"]:
        key = e["area"], e["day"]
        yield e, e["original_wrs"], paired[key], native[key]
    acquired = json.loads(RECEIPTS.read_bytes())["dates"]
    for e in acquired:
        if e["status"] == "ok" and e["area"] == "kiboko":
            yield e, e["wrs"], e["alternate"], e


def run():
    priors = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    folder = RESULTS / "radiometric_tie_diagnostic_maps"
    folder.mkdir(exist_ok=True)
    rows = []
    with scoped_estimator(estimates):
        for entry, grid, alt, scene in read_cases():
            result = joint.score_case(entry, grid, alt, scene, priors, True, folder)
            rows.append(result)
            print(entry["area"], entry["day"], len(result["overlap_folds"]), flush=True)
    cases = stats.date_table(rows, 32)
    groups = {a: [r for r in cases if r["area"] == a] for a in sorted({r["area"] for r in cases})}
    rank = {k: {a: fmean(r["scores"][k]["ndvi_mae"] for r in d) for a, d in groups.items()}
            for k in cases[0]["scores"]}
    write_json(OUT, {"dataset_role": "initial four development areas plus first-look Kiboko demoted to development",
                     "frozen_original_outer_result_remains_unchanged": True,
                     "candidate_date_scores": cases, "mean_ndvi_mae_by_area": rank,
                     "development_only": True})
    for k, scores in sorted(rank.items(), key=lambda r: fmean(r[1].values())):
        print(k, round(fmean(scores.values()), 6), {a: round(v, 6) for a, v in scores.items()}, flush=True)


if __name__ == "__main__":
    run()
