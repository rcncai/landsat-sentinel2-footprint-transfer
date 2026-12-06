"""Test whether separate MSI acquisitions can constrain the HLS view-angle residual."""

from collections import defaultdict
import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
import rasterio
from scipy.optimize import lsq_linear

import hls_v6_area_external as frozen
import hls_v6_area_historical_brdf_inputs as acquisition
import hls_v6_area_pan_scope as illumination
import hls_v6_area_temporal_headroom as sources
import hls_v6_blend_area_footprint as area
import hls_v6_paired_native_statistics as statistics
from hls_v6_area_brdf_headroom import GEO_VOL, build_ratio, from_angles
from hls_v6_atmosphere import kernels, prepared_alternative
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_pareto_case import NIRV_STATISTIC, asset, metrics
from hls_v6_pareto_statistics import table
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_HISTORICAL_MSI_BRDF_FIT.json"
MIN_FRAME_SUPPORT = .03
MIN_VIEW_SPAN = 3.
MIN_HELD_PIXELS = 256
MIN_TRAIN_PIXELS = 512
MODELS = {
    "area_history_ross_li": ("ross_li", 1, False),
    "area_history_signed_view": ("signed_view", 1, False),
    "area_history_ross_li_quadratic_time": ("ross_li", 2, False),
    "area_prior_history_ross_li": ("ross_li", 1, True),
}
PHYSICS = "area_history_ross_li"


def angular_variables(sza, vza, raa):
    view = np.stack(kernels(sza, vza, raa), axis=-1)
    nadir = np.stack(kernels(sza, np.zeros_like(vza), np.zeros_like(raa)), axis=-1)
    view_sensitivity = view / (1. + view @ GEO_VOL)[..., None]
    nadir_sensitivity = nadir / (1. + nadir @ GEO_VOL)[..., None]
    signed_angle = vza * np.cos(np.deg2rad(raa))
    return (view_sensitivity - nadir_sensitivity) * GEO_VOL, signed_angle


def load_history(receipts, frame):
    shape, transform, crs = frame
    days, values, features, records = [], [], [], []
    for row in receipts:
        if row["status"] != "ok":
            continue
        path = ROOT / row["path"]
        verify_source(path, row["sha256"])
        with rasterio.open(path) as file:
            if (file.shape, file.transform, file.descriptions, file.nodata) != (
                shape, transform, acquisition.BANDS, acquisition.NODATA
            ):
                raise ValueError("Historical source changed band order or pixel support")
            if file.crs != crs and not same_projected_mapping(crs.to_wkt(), file.crs.to_wkt()):
                raise ValueError("Historical source changed the target projection")
            encoded, vza, vaa, sza, saa, qa = file.read()
        good = ((qa >= 0) & ((qa & 63) == 0) & ((qa >> 6) <= 2)
                & (encoded > 500) & (encoded < 10000)
                & (vza >= 0) & (vza <= 1500) & (sza >= 0) & (sza <= 8000)
                & (saa >= 0) & (saa <= 36000) & (vaa >= 0) & (vaa <= 36000))
        fraction = float(good.mean())
        date_code = row["delta_days"]
        records.append({
            "date": row["context_date"],
            "days_from_anchor": date_code,
            "clear_valid_fraction": fraction,
            "eligible": fraction >= MIN_FRAME_SUPPORT,
        })
        if fraction < MIN_FRAME_SUPPORT:
            continue
        physics, signed = angular_variables(np.where(good, sza*.01, 35.), np.where(good, vza*.01, 0.),
                                            np.where(good, (saa-vaa)*.01, 0.))
        records[-1]["median_signed_view_degrees"] = float(np.median(signed[good]))
        days.append(date_code)
        values.append(np.where(good, encoded, 10000).ravel() * .0001)
        values[-1][~good.ravel()] = np.nan
        features.append(np.column_stack((physics.reshape(-1, 2), signed.ravel()/12.)))
    return (np.asarray(days, dtype=float), np.log(values), np.stack(features), records)


def support_groups(values):
    present = np.isfinite(values)
    date_bit = 1 << np.arange(values.shape[0])
    groups = np.unique(date_bit @ present, return_inverse=True)
    for group, code in enumerate(groups[0]):
        yield (code & date_bit) != 0, np.flatnonzero(groups[1] == group)


def time_design(days, degree):
    return np.polynomial.polynomial.polyvander(np.asarray(days)/16., degree)


def fit_history(days, values, features, angular, degree):
    model_size = features.shape[-1]
    date_count = len(days)
    result = {"n_input_dates": date_count, "coefficients": [0.]*model_size, "status": "insufficient_dates"}
    if date_count < degree+2:
        return result
    valid = np.isfinite(values)
    med = [np.median(v[n]) for v, n in zip(angular, valid, strict=True)]
    span = float(np.ptp(med))
    result["signed_view_span_degrees"] = span
    if span < MIN_VIEW_SPAN:
        return result | {"status": "insufficient_view_span"}
    counts = valid.sum(axis=1)
    scale = np.sqrt(counts.max()/counts)
    design = time_design(days, degree)
    gram = np.zeros((model_size, model_size))
    cross = np.zeros(model_size)
    usable = 0
    for dates, pixels in support_groups(values):
        if dates.sum() < degree+2:
            continue
        w = scale[dates]
        time = design[dates] * w[:, None]
        residual = np.eye(len(time)) - time @ np.linalg.pinv(time)
        x = features[dates][:, pixels] * w[:, None, None]
        x = (residual @ x.reshape(len(time), -1)).reshape(-1, model_size)
        y = (residual @ (values[dates][:, pixels]*w[:, None])).ravel()
        gram += x.T @ x
        cross += x.T @ y
        usable += len(pixels)
    result["pixels_with_temporal_dofs"] = usable
    if usable < MIN_TRAIN_PIXELS:
        return result | {"status": "insufficient_shared_support"}
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    result["unscaled_gram_eigenvalues"] = eigenvalues.tolist()
    if eigenvalues[0] <= max(1e-12, 1e-10*eigenvalues[-1]):
        return result | {"status": "rank_deficient"}
    amplitude = np.sqrt(eigenvalues)
    upper = 1. if model_size == 2 else .10
    coefficients = lsq_linear(amplitude[:, None]*eigenvectors.T, (eigenvectors.T @ cross)/amplitude,
                              bounds=(-upper, upper), method="bvls", tol=1e-10)
    if not coefficients.success:
        raise RuntimeError("The bounded historical BRDF fit did not converge")
    return result | {
        "coefficients": coefficients.x.tolist(),
        "status": "estimated",
        "condition_number": float(amplitude[-1]/amplitude[0]),
        "number_of_coefficients_on_bound": int(np.count_nonzero(np.isclose(abs(coefficients.x), upper, atol=.00001))),
    }


def leave_date_out(days, values, features, receipts):
    results = []
    for held, t0 in enumerate(days):
        training = np.arange(len(days)) != held
        if not days.min() < t0 < days.max() or training.sum() < 3:
            continue
        train_time = days[training]
        train_data = values[training]
        train_x = features[training]
        train_ang = train_x[:, :, 2]*12.
        estimates = [
            fit_history(train_time, train_data, train_x[..., q], train_ang, 1)
            for q in (slice(0, 2), slice(2, 3))
        ]
        coefficients = np.zeros((3, 3))
        coefficients[0, 1] = estimates[0]["coefficients"][0]
        coefficients[1, 1] = estimates[0]["coefficients"][1]
        coefficients[2, 2] = estimates[1]["coefficients"][0]
        losses, n = np.zeros(3), 0
        for subset, present in support_groups(train_data):
            if subset.sum() < 3 or not train_time[subset].min() < t0 < train_time[subset].max():
                continue
            pixels = present[np.isfinite(values[held, present])]
            if not len(pixels):
                continue
            w = (time_design([t0], 1) @ np.linalg.pinv(time_design(train_time[subset], 1)))[0]
            baseline = w @ train_data[subset][:, pixels]
            x_difference = features[held, pixels] - np.einsum("t,tpk->pk", w, train_x[subset][:, pixels])
            evaluated = np.exp(baseline[:, None] + x_difference @ coefficients)
            n += len(pixels)
            losses += abs(evaluated - np.exp(values[held, pixels, None])).sum(axis=0)
        if n >= MIN_HELD_PIXELS:
            date = next(r["date"] for r in receipts if r["days_from_anchor"] == t0)
            results.append({"date": date, "n_pixels": n, "mean_absolute_reflectance_error": dict(zip(
                ("time_only", "ross_li", "signed_view"), (losses/n).tolist(), strict=True)),
                "ross_li_fit": estimates[0], "signed_view_fit": estimates[1]})
    return results


def historical_scores(days, values, features):
    estimates = {}
    signed = features[..., 2]*12.
    for name, (feature, degree, prior_only) in MODELS.items():
        selected = (days < 0) if prior_only else np.full(len(days), True)
        cols = slice(0, 2) if feature == "ross_li" else slice(2, 3)
        estimates[name] = fit_history(days[selected], values[selected], features[selected, :, cols], signed[selected], degree)
    return estimates


def angle_corrections(optical, indices, estimates):
    ij = tuple(indices.T)
    s, l = [from_angles(optical, instrument)[ij] for instrument in ("s", "l")]
    powers = []
    for name in ("s", "l"):
        raa = optical[name, "SAA"][ij] - optical[name, "VAA"][ij]
        powers.append(optical[name, "VZA"][ij] * np.cos(np.deg2rad(raa))/12.)
    available = np.isfinite(s+l).all(axis=-1) & np.isfinite(powers[0]+powers[1])
    s, l = [np.where(available[:, None], field, 0.) for field in (s, l)]
    delta = np.where(available, powers[1]-powers[0], 0.)
    factors = {}
    for method, output in estimates.items():
        coefficients = np.asarray(output["coefficients"])
        if MODELS[method][0] == "ross_li":
            factors[method] = build_ratio(s, l, GEO_VOL*(1.+coefficients))
        else:
            factors[method] = np.exp(delta*coefficients[0])
    return factors, available


def score_transfer(case, row, shifts, estimates):
    recovered = sources.scene(case, row, shifts)
    indices, bands = recovered["indices"], recovered["bands"]
    truth, official, primary, shifted, average = np.moveaxis(bands, 1, 0)
    optical, *_ = prepared_alternative(case["alternate"], case)
    shape = optical["s", "SZA"].shape
    corrected, available = angle_corrections(optical, indices, estimates)
    quadrant = 2*(indices[:, 0] >= shape[0]//2) + (indices[:, 1] >= shape[1]//2)
    fits = []
    for fold in row["overlap_folds"]:
        keep = quadrant == fold["quadrant"]
        expected = fold["limited_donor_scores"]["32"]
        methods = {
            "official": metrics(official[keep], truth[keep]),
            area.AREA_NO_WARP: metrics(primary[keep], truth[keep]),
            area.AREA_MEASURED: metrics(shifted[keep], truth[keep]),
            "area_equal_average": metrics(average[keep], truth[keep]),
        }
        for method in (area.AREA_NO_WARP, area.AREA_MEASURED):
            frozen.recompare(expected[method], methods[method])
        for method, factor in corrected.items():
            target = np.column_stack((primary[keep, 0], np.clip(primary[keep, 1]*factor[keep], .00005, 1.)))
            methods[method] = metrics(target, truth[keep])
        fits.append({"quadrant": fold["quadrant"], "n": int(keep.sum()), "limited_donor_scores": {"32": methods}})
    return fits, float(available.mean())


def cv_summary(test_rows):
    dates = [r for v in test_rows.values() for r in v]
    base = "mean_absolute_reflectance_error"
    return {
        "n_retained_held_dates": len(dates),
        "n_held_pixels": sum(r["n_pixels"] for r in dates),
        "equal_date_mae": {m: fmean(r[base][m] for r in dates) for m in ("time_only", "ross_li", "signed_view")},
        "n_dates_won_over_time_only": {m: sum(r[base][m] < r[base]["time_only"] for r in dates)
                                       for m in ("ross_li", "signed_view")},
        "n_physics_beats_empirical": sum(r[base]["ross_li"] < r[base]["signed_view"] for r in dates),
        "n_held_dates_with_estimated_physics": sum(r["ross_li_fit"]["status"] == "estimated" for r in dates),
    }


def paired_summary(fits):
    by_date = table(fits)
    all_scores = {}
    for method in MODELS:
        with patch.multiple(statistics, CANDIDATE=method, METRICS=statistics.METRICS+(NIRV_STATISTIC,)):
            all_scores[method] = statistics.robust_summary(by_date)
    return all_scores


def run():
    catalogue = json.loads(acquisition.OUT.read_bytes())["observations"]
    parent = json.loads(illumination.OUT.read_bytes())
    high = {(r["area"], r["day"]) for r in parent["rows"]
            if r["relative_discrepancy_scope_indicator"] > parent["prior_hls_nominal_relative_difference"]}
    summaries, held_scores, scoring = {}, {}, []
    for panel, digest, cases, geometry, rows in sources.panels():
        for row in rows:
            tag = f'{row["area"]}:{row["day"]}'
            if tag not in catalogue:
                continue
            archived = catalogue[tag]
            if archived["source_study_sha256"] != digest:
                raise ValueError("The original product selection differs from the historical input receipt")
            key = row["site"], row["day"]
            case = cases[key]
            _, frame = asset(case["layers"], "s", "B8A")
            days, values, features, receipts = load_history(archived["context"], frame)
            estimates = historical_scores(days, values, features)
            held_scores[tag] = leave_date_out(days, values, features, receipts)
            fits, support = score_transfer(case, row, geometry["measured"][":".join(key)], estimates)
            summaries[tag] = {"context": receipts, "fits": estimates, "target_angular_support_fraction": support,
                              "source_panel": panel, "source_study_sha256": digest,
                              "high_photometric_discrepancy_in_prior_diagnostic": (row["area"], row["day"]) in high}
            scoring.append({k: row[k] for k in ("area", "day", "site")} | {"overlap_folds": fits})
            print(tag, "history =", len(days), "held =", len(held_scores[tag]),
                  "coefficients =", {m: (x["status"], x["coefficients"]) for m, x in estimates.items()}, flush=True)
    if set(summaries) != set(catalogue):
        raise ValueError("Scoring did not recover all acquired historical anchors")
    high_scored = [r for r in scoring if (r["area"], r["day"]) in high]
    write_json(OUT, {
        "scope": "already-opened target areas and dates; only separately acquired S30 dates estimated angular parameters",
        "landsat_used_only_for_target_evaluation_of_new_slope": True,
        "baseline_uses_the_archived_32_remote_pair_donors_per_fold": True,
        "history_fmask": "clear bits 0 through 5; aerosol class 0 through 2; B8A in (0.05, 1); VZA in [0, 15] degrees",
        "history_minimum_valid_frame_fraction": MIN_FRAME_SUPPORT,
        "history_minimum_signed_view_span_degrees": MIN_VIEW_SPAN,
        "equal_date_weighting_in_history": "per-date contributions weighted inversely by shared source clear count",
        "local_time_trend_is_fitted_per_pixel": True,
        "conditional_on_sza_reference_approximation": "history tangent linearized around HLS B8A view normalization at nadir and source SZA",
        "photo_discrepancy_classification_is_retrospective": True,
        "estimated_by_anchor": summaries,
        "held_history_summary": cv_summary(held_scores),
        "held_history_by_anchor": held_scores,
        "same_day_target_32_donor_summary": paired_summary(scoring),
        "retrospective_high_discrepancy_target_summary": paired_summary(high_scored),
        "same_day_target_32_donor_folds": scoring,
    })


if __name__ == "__main__":
    run()
