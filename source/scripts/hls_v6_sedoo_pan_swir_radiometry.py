"""Screen independently observed cross-band radiometric residuals on opened HLS scenes."""

import argparse
from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_pan_common_gain as gain
import hls_v6_area_pan_radiometry as pan
import hls_v6_area_pan_sparse as historical
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_blend_area_footprint as area
import hls_v6_blend_product as transfer
import hls_v6_sedoo_pan_product as frozen
from hls_v6_sedoo_pan_replay import selected_intervals
import hls_v6_sedoo_pan_resolution_attribution as scales
import hls_v6_sedoo_pan_switch_maps as maps
from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset, metrics
from scientific_replay import verify_source


OUT = frozen.data.BASE / "PAN_SWIR_RADIOMETRY_DEVELOPMENT.json"
GEOMETRY_OUT = frozen.data.BASE / "PAN_SWIR_RADIOMETRY_GEOMETRY_DEVELOPMENT.json"
COVARIANCE_OUT = frozen.data.BASE / "PAN_SWIR_RADIOMETRY_COVARIANCE_DEVELOPMENT.json"
CANDIDATE = "matched_area_cross_band_agreement_gain"
PAN_ONLY = "matched_area_pan_only_log_gain"
SWIR_ONLY = "matched_area_swir1_only_log_gain"
ORDINARY_MEAN = "matched_area_mean_log_discrepancy_gain"
RIDGE_SHARED = "matched_area_ordinary_two_observation_ridge_common_gain"
RIDGE_SPECTRAL = "matched_area_ordinary_two_observation_ridge_bandwise_gain"
BOUNDED_GEOMETRY = "cross_band_common_gain_after_bounded_residual_alignment"
PLAIN_GEOMETRY = "cross_band_common_gain_after_unregularized_residual_alignment"
ALTERNATE_GEOMETRY = "cross_band_common_gain_at_alternative_alignment"
COVARIANCE_WEIGHTED = "cross_band_common_gain_with_measured_covariance"
NEW_METHODS = (CANDIDATE, PAN_ONLY, SWIR_ONLY, ORDINARY_MEAN, RIDGE_SHARED, RIDGE_SPECTRAL)
CONTROLS = ("official", scales.MATCHED, frozen.area.AREA_MEASURED, historical.PHYSICAL, gain.VISIBLE,
            "whole_area_equal_mean_swir1_visible_displacement")
METHODS = (*CONTROLS, *NEW_METHODS)
DONORS = 32


def log_ratio(measured, predicted):
    keep = np.isfinite(measured + predicted) & (measured > 0.) & (predicted > 0.)
    values = np.divide(measured, predicted, out=np.full_like(measured, np.nan), where=keep)
    return np.log(values)


def recenter(field, outside):
    usable = outside & np.isfinite(field)
    return field - np.median(field[usable]) if usable.any() else field


def shortwave(case, frame):
    fields = {}
    for (side, bands) in (("l", ("B06", "B07")), ("s", ("B11", "B12"))):
        flags, qa_frame = asset(case["layers"], side, "Fmask")
        if qa_frame != frame:
            raise ValueError("The SWIR quality mask moved away from the registered product lattice")
        clear = (np.nan_to_num(flags, nan=255.).astype(np.uint16) & 63) == 0
        for band in bands:
            raw, grid = asset(case["layers"], side, band)
            if grid != frame:
                raise ValueError("The SWIR raster moved away from the registered product lattice")
            fields[side, band] = np.where(clear & (raw > 0.), raw * .0001, np.nan)
    return fields


def observations(observed_pan, expected_pan, shortwave_bands, direction, frame, outside, receivers):
    model = pan.estimate_offset_and_scale(expected_pan[outside], observed_pan[outside])
    visible = np.full(expected_pan.shape, np.nan) if model is None else log_ratio((observed_pan - model[0]) / model[1], expected_pan)
    shortwave1, shortwave2 = (log_ratio(shortwave_bands["l", b], swir.moved(shortwave_bands["s", a], direction, frame))
                             for b, a in (("B06", "B11"), ("B07", "B12")))
    visible, shortwave1, shortwave2 = (recenter(v, outside) for v in (visible, shortwave1, shortwave2))
    common = np.isfinite(visible + shortwave1)
    visible, shortwave1 = (np.where(common, field, np.nan) for field in (visible, shortwave1))
    same_sign = visible * shortwave1 > 0.
    shared = np.where(common, np.where(same_sign, np.sign(visible) * np.minimum(abs(visible), abs(shortwave1)), 0.), np.nan)
    auxiliary = receivers & common & np.isfinite(shortwave2)
    independent = None
    if auxiliary.any():
        both = auxiliary & same_sign
        independent = {"n_all_three_observations": int(auxiliary.sum()), "n_pan_swir1_same_sign": int(both.sum()),
                       "swir2_sign_agrees_with_visible_all": float(np.mean(visible[auxiliary] * shortwave2[auxiliary] > 0.)),
                       "swir2_sign_agrees_when_visible_and_swir1_agree": (
                           float(np.mean(visible[both] * shortwave2[both] > 0.)) if both.any() else None)}
    return {CANDIDATE: shared, PAN_ONLY: visible, SWIR_ONLY: shortwave1, ORDINARY_MEAN: .5 * (visible + shortwave1)}, independent, shortwave2


def separate_geometry(feature, shortwave2, measured_bands, pan_start, pan_alternate, start, alternate, frame, training, receiving):
    """Partition a two-band discrepancy along the direction bracketed by two measured alignments."""
    shifts = [log_ratio(pan_alternate, pan_start)]
    for band in ("B11", "B12"):
        s = measured_bands["s", band]
        shifts.append(log_ratio(swir.moved(s, alternate, frame), swir.moved(s, start, frame)))
    visible_geometry, swir1_geometry, swir2_geometry = (recenter(values, training) for values in shifts)
    difference = feature[PAN_ONLY] - feature[SWIR_ONLY]
    leverage = visible_geometry - swir1_geometry
    common = np.isfinite(leverage + difference)
    reference = difference[training & common]
    noise = max(1e-8, float(1.4826 * np.median(abs(reference - np.median(reference))))) if reference.size else 1e-8
    plain = np.divide(difference, leverage, out=np.zeros_like(leverage), where=common & (abs(leverage) > 1e-10)).clip(0., 1.)
    bounded = np.divide(leverage * difference, leverage ** 2 + noise ** 2, out=np.zeros_like(leverage), where=common).clip(0., 1.)
    base = feature[ORDINARY_MEAN]
    mean_effect = .5 * (visible_geometry + swir1_geometry)
    values = {name: np.where(common, base - fraction * mean_effect, base)
              for name, fraction in ((BOUNDED_GEOMETRY, bounded), (PLAIN_GEOMETRY, plain), (ALTERNATE_GEOMETRY, 1.))}
    support = receiving & common & np.isfinite(swir2_geometry + shortwave2)
    observed = shortwave2[support]
    evidence = {"independent_swir2_n": int(support.sum()), "different_band_registration_noise_log": noise}
    if support.any():
        evidence |= {"fraction_identifiable_at_noise_level": float(np.mean(abs(leverage[support]) >= noise)),
                     "mean_bounded_fraction_of_alternative_shift": float(np.mean(bounded[support])),
                     "independent_swir2_mae_unadjusted": float(np.mean(abs(observed - base[support]))),
                     "independent_swir2_mae_after_bounded_geometry": float(np.mean(abs(observed - values[BOUNDED_GEOMETRY][support]
                                                                                        - bounded[support] * swir2_geometry[support])))}
    return values, evidence


def minimum_variance_common_mode(feature, training):
    """Give two unit-response signals the minimum measured variance with weights summing to one."""
    visible, infrared = feature[PAN_ONLY], feature[SWIR_ONLY]
    valid = training & np.isfinite(visible + infrared)
    weight = .5
    if valid.sum() >= 32:
        registered = np.stack((visible[valid], infrared[valid]))
        pair_difference = registered[0] - registered[1]
        variance = np.var(pair_difference)
        if variance > 1e-12:
            cov = np.mean((registered[1] - registered[1].mean()) * (pair_difference - pair_difference.mean()))
            weight = float(np.clip(-cov / variance, 0., 1.))
    return weight * visible + (1. - weight) * infrared, {"n_non_receiver_observations": int(valid.sum()), "visible_weight": weight}


def donor_predictions(geometry, quadrant, ties, weights, labels, receiving):
    moved, direct = geometry[10][quadrant // 2]
    _, _, coarse, atmosphere = geometry[6][quadrant // 2]

    def predict(train, target):
        indexes = tuple(axis[train] for axis in ties)
        return transfer.predict(*(transfer.fit(x, atmosphere, indexes, target, labels[train], weights[train])
                                  for x in (direct, moved, coarse)))

    fitted = np.empty_like(labels)
    group = np.arange(DONORS) % 4
    for subset in range(4):
        test = group == subset
        fitted[test] = predict(~test, tuple(axis[test] for axis in ties))
    full = predict(np.ones(DONORS, dtype=bool), receiving)
    return full, np.log(labels) - np.log(fitted), group


def two_band_gain(features, response, weights, groups, destination):
    finite = np.isfinite(features).all(axis=1)
    result = np.zeros(len(destination))
    if finite.sum() < historical.MIN_FINITE_TIES:
        return result
    good = np.isfinite(destination).all(axis=1)

    def fit(train, test, penalty):
        x, y, w = features[train], response[train], weights[train]
        middle = np.average(x, axis=0, weights=w)
        x = x - middle
        spread = np.maximum(np.sqrt(np.average(x ** 2, axis=0, weights=w)), 1e-6)
        matrix = x / spread
        centered = y - np.average(y, weights=w)
        sqrt = np.sqrt(w)
        penalty_rows = np.sqrt(penalty * w.sum()) * np.eye(x.shape[1])
        design = np.vstack((matrix * sqrt[:, None], penalty_rows))
        slope = np.linalg.lstsq(design, np.r_[centered * sqrt, [0., 0.]], rcond=None)[0]
        return (np.clip(test - middle, x.min(axis=0), x.max(axis=0)) / spread) @ slope

    scores = []
    for penalty in (0., .01, .1, 1., 10.):
        sections = []
        for group in range(4):
            train, test = finite & (groups != group), finite & (groups == group)
            if not test.any():
                continue
            held = fit(train, features[test], penalty)
            sections.append(np.average(abs(response[test] - np.median(response[train]) - held), weights=weights[test]))
        scores.append((fmean(sections), penalty))
    result[good] = fit(finite, destination[good], min(scores)[1])
    return result


def corrections(baseline, feature, residual, ties, receiving, weights, groups):
    results = {}
    for name, field in feature.items():
        slope = historical.fit_shape(field[ties], residual[:, 1], weights, relative=True)
        log_gain = historical.adjustment(field[receiving], slope)
        results[name] = gain.preserve_ratio(baseline, np.clip(baseline[:, 1] * np.exp(log_gain), .00005, 1.))
    both = np.stack((feature[PAN_ONLY], feature[SWIR_ONLY]), axis=-1)
    red_log, nir_log = (two_band_gain(both[ties], part, weights, groups, both[receiving]) for part in residual.T)
    results[RIDGE_SHARED] = gain.preserve_ratio(baseline, np.clip(baseline[:, 1] * np.exp(nir_log), .00005, 1.))
    results[RIDGE_SPECTRAL] = np.clip(baseline * np.exp(np.column_stack((red_log, nir_log))), .00005, 1.)
    return results


def original_panchromatic(case, archived, offset):
    captured = []

    def measure(existing, feature, sources, target, weights, group, shape):
        controls = gain.extend(existing, feature, sources, target, weights, group, shape)
        captured.append({historical.PHYSICAL: existing[historical.PHYSICAL], gain.VISIBLE: controls[gain.VISIBLE]})
        return controls

    historical.inspect(case, archived, offset["offsets"][frozen.geometry.PAN], offset["panchromatic"],
                       offset["sentinel_visible"], additional_predictions=measure)
    return captured


def scene(case, archived, offset, qualification, previous_scale, geometry_trial, covariance_trial, names):
    probed = offset["offsets"]
    measured = probed[frozen.geometry.PAN]
    directions = probed[frozen.geometry.physical.DEGRADED]
    initial = area.prepare_transfer(case, measured)
    prepared = area.prepare_transfer(case, directions)
    raw, truth, frame, zero, _, support, *_ = initial
    product_states = ((frozen.area.AREA_MEASURED, measured),
                      ("whole_area_equal_mean_swir1_visible_displacement", probed[frozen.geometry.MEAN]))
    established = {name: frozen.predictions(case, archived, geometry, support) for name, geometry in product_states}
    shortwave_bands = shortwave(case, frame)
    measured_pan, proxy = pan.synchronized_pan(case, frame, offset["panchromatic"], offset["sentinel_visible"], directions)
    if geometry_trial:
        alternative = probed[frozen.geometry.SWIR]
        _, other_proxy = pan.synchronized_pan(case, frame, offset["panchromatic"], offset["sentinel_visible"], alternative)
    panchromatic_controls = original_panchromatic(case, archived, offset)
    yy, xx = np.indices(frame[0])
    quadrant = 2 * (yy >= frame[0][0] // 2) + (xx >= frame[0][1] // 2)
    allowed, quality_frame = frozen.temporal.registration.anchor_support(qualification)
    if frame[:2] != quality_frame[:2] or not frozen.temporal.registration.same_projected_mapping(quality_frame[2], frame[2].to_wkt()):
        raise ValueError("The original qualification changed lattice")
    rows, coordinates, all_values = [], [], []
    for index, original in enumerate(archived["overlap_folds"]):
        q = original["quadrant"]
        here = quadrant == q
        receiving = here & support
        outside = support & (ndimage.distance_transform_edt(~here, sampling=30) >= 600.)
        available = transfer.thin(outside, 8)
        select = transfer.space_filling_indices(available, DONORS)
        ties = tuple(axis[select] for axis in available)
        weights = 1. / (1. + (((zero[ties] - raw[ties]) / [.003, .010]) ** 2).mean(axis=1))
        target = truth[receiving]
        baseline, residual, groups = donor_predictions(prepared, q, ties, weights, truth[ties], receiving)
        before = previous_scale["overlap_folds"][index]["limited_donor_scores"]["32"]
        frozen.scorer.area.recompare(metrics(baseline, target), before[scales.MATCHED])
        vector = directions[q // 2]["measurement_shift_row_col_metres"]
        features, independent, shortwave2 = observations(measured_pan, proxy[q // 2], shortwave_bands,
                                                        vector, frame, outside, receiving)
        geometry_evidence = None
        if geometry_trial:
            additions, geometry_evidence = separate_geometry(features, shortwave2, shortwave_bands, proxy[q // 2], other_proxy[q // 2],
                                                             vector, alternative[q // 2]["measurement_shift_row_col_metres"],
                                                             frame, outside, receiving)
            features |= additions
        weight_evidence = None
        if covariance_trial:
            features[COVARIANCE_WEIGHTED], weight_evidence = minimum_variance_common_mode(features, outside)
        predictions = {"official": raw[receiving], scales.MATCHED: baseline, **panchromatic_controls[index]}
        for name, versions in established.items():
            block, values, test = versions[index]
            if block != q:
                raise ValueError("Original control changed spatial fold")
            np.testing.assert_array_equal(target, test)
            predictions[name] = values[7]
        predictions.update(corrections(baseline, features, residual, ties, receiving, weights, groups))
        scores = {method: metrics(prediction, target) for method, prediction in predictions.items()}
        for name in (n for n in CONTROLS if n != scales.MATCHED):
            frozen.scorer.area.recompare(scores[name], original["limited_donor_scores"]["32"][name])
        strongest = predictions[historical.PHYSICAL][:, 1]
        reference_errors = target[:, 1] - strongest
        upper = {k: pan.spatial_teacher(reference_errors, feature[receiving] * strongest, receiving) for k, feature in features.items()}
        row = {"quadrant": q, "n": len(target), "limited_donor_scores": {"32": scores},
               "independent_swir2_signs": independent, "reference_informed_headroom_on_strongest_nir": upper}
        if covariance_trial:
            row["visible_swir1_covariance_evidence"] = weight_evidence
        if geometry_trial:
            sign = features[PAN_ONLY][receiving] * features[SWIR_ONLY][receiving]
            scope = {"cross_band_agreement": sign > 0., "cross_band_conflict": sign < 0.}
            row["registered_geometry_partition"] = geometry_evidence
            row["observation_scope"] = {k: {"n": int(area.sum()), "scores": {name: metrics(values[area], target[area])
                                          for name, values in predictions.items()}} for k, area in scope.items() if area.any()}
            improved_control = predictions[ORDINARY_MEAN][:, 1]
            remaining = target[:, 1] - improved_control
            row["reference_informed_headroom_after_mean_discrepancy"] = {
                key: pan.spatial_teacher(remaining, features[key][receiving] * improved_control, receiving)
                for key in (CANDIDATE, SWIR_ONLY, BOUNDED_GEOMETRY)}
        rows.append(row)
        y, x = np.where(receiving)
        keep = allowed[receiving]
        east, north = frame[1] * (x[keep] + .5, y[keep] + .5)
        coordinates.append(np.floor(np.column_stack((east, north)) / 30).astype(np.int64))
        all_values.append(np.column_stack((frozen.temporal.nirv(target),
                                          *(frozen.temporal.nirv(predictions[k]) for k in names)))[keep])
    xy = np.concatenate(coordinates)
    keys = xy[:, 0] * 1_000_000 + xy[:, 1]
    return rows, {"keys": keys, "coordinates": xy, "values": np.concatenate(all_values), "crs": frame[2].to_wkt()}


def summary(rows, intervals, plan, primary, methods):
    trial_plan = plan | {"candidate": primary, "strongest_same_information_controls":
                         [name for name in methods if name not in ("official", primary)]}
    spatial = frozen.scorer.summarize(rows, trial_plan)
    with patch.multiple(frozen.temporal.paired, CANDIDATE=primary, METRICS=frozen.temporal.METRICS):
        temporal = frozen.temporal.paired.robust_summary(intervals)
    return spatial, temporal


def run(sample, geometry_trial, covariance_trial):
    frozen.verify_sources()
    prior, scale, plan = (frozen.read(path) for path in (frozen.OUT, scales.OUT, frozen.data.PLAN))
    verify_source(frozen.OUT, scale["frozen_product_results_sha256"])
    verify_source(frozen.geometry.OUT, scale["pre-product_geometry_sha256"])
    inputs, qa, partners, offset = (maps.lookup(path, field) for path, field in (
        (frozen.data.INPUTS, "dates"), (frozen.cohort.QUALITY, "records"), (frozen.data.ENDPOINTS, "dates"), (frozen.geometry.OUT, "dates")))
    scale_dates = {(row["area"], row["day"]): row for row in scale["dates"]}
    scale_switches = {(row["area"], *row["dates"]): row for row in scale["intervals"]}
    methods = (*METHODS, BOUNDED_GEOMETRY, PLAIN_GEOMETRY, ALTERNATE_GEOMETRY) if geometry_trial else METHODS
    primary = BOUNDED_GEOMETRY if geometry_trial else CANDIDATE
    if covariance_trial:
        methods = (*methods, COVARIANCE_WEIGHTED)
        primary = COVARIANCE_WEIGHTED
    sample_days = {(r["area"], r["sentinel_day"]) for r in selected_intervals(prior, plan)} if sample else None
    spatial_rows, captures, intervals = [], {}, []
    for source in prior["dates"]:
        key = source["area"], source["day"]
        if sample_days is not None and key not in sample_days:
            continue
        for name, digest in prior["source_hashes"][":".join(key)].items():
            verify_source(ROOT / name, digest)
        folds, captures[key] = scene(inputs[key], source, offset[key], qa[key], scale_dates[key], geometry_trial, covariance_trial, methods)
        spatial_rows.append({k: source[k] for k in ("area", "site", "day", "conserved_support")} | {"overlap_folds": folds})
        print(*key, len(folds), flush=True)

    for old in prior["intervals"]:
        a, anchor = old["area"], old["sentinel_day"]
        if (a, anchor) not in captures:
            continue
        other = next(day for day in old["dates"] if day != anchor)
        partner = partners[a, other]
        observed = frozen.temporal.reference.observation(partner["layers"], frozen.temporal.registration.l30_support(
            {"layers": partner["quality_layers"]}))
        same = captures[a, anchor]
        first, last = (same, observed) if anchor < other else (observed, same)
        before, after, count = frozen.temporal.aggregate_intersection(first, last)
        truth = after[:, 0] - before[:, 0]
        predicted = after[:, :1] - before[:, 1:] if anchor < other else after[:, 1:] - before[:, :1]
        if (len(truth), count) != (old["n_90m_cells"], old["n_30m_pixels"]):
            raise ValueError("A new method changed the actual application support")
        scores = {name: frozen.temporal.values_change(predicted[:, i], truth) for i, name in enumerate(methods)}
        for name in (n for n in CONTROLS if n != scales.MATCHED):
            frozen.temporal.verify_scores(scores[name], old["scores"][name])
        frozen.temporal.verify_scores(scores[scales.MATCHED], scale_switches[a, *old["dates"]]["scores"][scales.MATCHED])
        intervals.append({k: old[k] for k in ("area", "dates", "n_90m_cells")} | {"scores": scores})
    spatial, temporal = summary(spatial_rows, intervals, plan, primary, methods)
    for name in methods:
        print(name, spatial["summary"]["mean_date_scores"][name]["nir_mae"], temporal["mean_date_scores"][name]["mae"], flush=True)
    if not sample:
        destination = COVARIANCE_OUT if covariance_trial else GEOMETRY_OUT if geometry_trial else OUT
        write_json(destination, {"scope": "development on opened windows; teacher diagnostics use receiver reference only as labeled",
                         "freeze_sha256": checksum(frozen.OUT), "resolution_attribution_sha256": checksum(scales.OUT),
                         "independent_signal": "actual reflectance residual from B06/B11 and centered PAN after support matching",
                         "same_day": spatial, "actual_nirv_switch": temporal, "dates": spatial_rows, "intervals": intervals})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sample", action="store_true")
    cli.add_argument("--geometry", action="store_true")
    cli.add_argument("--covariance", action="store_true")
    args = cli.parse_args()
    run(args.sample, args.geometry, args.covariance)
