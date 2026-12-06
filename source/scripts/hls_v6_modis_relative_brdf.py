"""Investigate actual pre-overpass MODIS angular observations and HLS NIR residuals."""

import argparse
from calendar import isleap
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import numpy as np
from affine import Affine
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from scipy import ndimage, optimize

import hls_v6_landsat8_c1_prospective_trial as trial
import hls_v6_modis_directional_observations as modis
import hls_v6_native_nir_support_product as original
from hls_v5_products import checksum
from hls_v6_atmosphere import BRDF, kernels, read_native
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import metrics
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


MODIS_FIT = modis.BASE / "MODIS_INDEPENDENT_ANGULAR_ESTIMATES.json"
HLS_TEST = modis.BASE / "MODIS_INDEPENDENT_ANGULAR_PRODUCT_TEST.json"
HLS_FIXED = np.asarray(BRDF["B8A"])[1:] / BRDF["B8A"][0]
MIN_SAMPLES = 8
MIN_BLOCKS = 5
COEFFICIENT_MAX = 2. * HLS_FIXED
BRANCHES = (original.SHARP, original.RIDGE)


def solar_noon(day, latitude):
    phase = 2. * np.pi * (day.timetuple().tm_yday - 1) / (365 + isleap(day.year))
    declination = (.006918 - .399912 * np.cos(phase) + .070257 * np.sin(phase)
                   - .006758 * np.cos(2 * phase) + .000907 * np.sin(2 * phase)
                   - .002697 * np.cos(3 * phase) + .00148 * np.sin(3 * phase))
    return abs(latitude - np.rad2deg(declination))


def observed(received, nadir):
    measurements, shared = [], None
    lookup = {date.fromisoformat(r["day"]).toordinal(): modis.rasters(r) for r in nadir}
    for entry in received:
        candidate, frame = modis.rasters(entry)
        if candidate is None:
            continue
        if shared is None:
            shared = frame
        if shared != frame:
            raise ValueError("The original Terra and Aqua measurements have different coverage")
        accepted = modis.valid_dates(entry, candidate)
        first_day = date.fromisoformat(entry["hls_day"]) - timedelta(days=modis.INTERVAL)
        accepted[accepted < first_day.toordinal()] = -1
        sr = candidate[modis.BANDS[0]].astype(float) * .0001
        sza, vza, raa = [candidate[name].astype(float) * .01 for name in modis.ANGLE]
        land = (accepted > 0) & (sza >= 0.) & (sza <= 75.) & (vza >= 0.) & (vza <= 65.) & (abs(raa) <= 180.)
        source, normal, local_noon = [np.full(sr.shape, np.nan) for _ in range(3)]
        y, x = np.indices(sr.shape)
        east, north = shared[1] * (x + .5, y + .5)
        _, latitude = Transformer.from_crs(shared[2], 4326, always_xy=True).transform(east, north)
        for ordinal in np.unique(accepted[land]):
            data, native = lookup.get(int(ordinal), (None, None))
            if data is None:
                continue
            if native != shared:
                raise ValueError("The exact-day MODIS NBAR is on a different native grid")
            value = data[modis.NADIR[0]].astype(float) * .0001
            good = land & (accepted == ordinal) & (data[modis.NADIR[1]] == 0) & (value > .03) & (value <= 1.)
            source[good], normal[good] = sr[good], value[good]
            local_noon[good] = solar_noon(date.fromordinal(int(ordinal)), latitude[good])
        observed_kernel = np.stack(kernels(sza, vza, raa), axis=-1)
        noon_kernel = np.stack(kernels(local_noon, 0., 0.), axis=-1)
        measurements.append({"composite_start": entry["day"], "platform": entry["platform"], "vza": vza,
                             "source_reflectance": source, "nbar": normal, "acquisition_ordinal": accepted,
                             "observed": observed_kernel, "noon": noon_kernel})
    return measurements, shared


def evaluate_ratio(parameters, considered, standard):
    return (1. + np.sum(considered * parameters, axis=-1)) / (1. + np.sum(standard * parameters, axis=-1))


def fit(query, considered, standard):
    terms = considered - query[:, None] * standard
    response = query - 1.
    coefficients = optimize.lsq_linear(terms, response, bounds=(0., COEFFICIENT_MAX)).x
    return coefficients, np.linalg.svd(terms, compute_uv=False)


def diagnose(acquisitions, frame):
    if not acquisitions or frame is None:
        return {"status": "no_actual_directional_and_nbar_match", "cells": []}
    packed = {key: np.stack([a[key] for a in acquisitions]) for key in ("source_reflectance", "nbar", "observed", "noon", "vza")}
    group = np.array([a["composite_start"] for a in acquisitions])
    platform = np.array([a["platform"] for a in acquisitions])
    dates = np.stack([a["acquisition_ordinal"] for a in acquisitions])
    cells, method = [], {n: [] for n in ("fixed_hls_coefficients", "modis_local_coefficients", "no_angular_correction")}
    paired_actual_dates = defaultdict(list)
    for row, col in np.ndindex(frame[0]):
        source, nadir, direction, standard, zenith = [packed[k][:, row, col] for k in packed]
        present = np.isfinite(source + nadir)
        n = int(present.sum())
        grouped = np.unique(group[present])
        if n < MIN_SAMPLES or len(grouped) < MIN_BLOCKS or np.unique(platform[present]).size < 2:
            continue
        ratio = source[present] / nadir[present]
        full, singular = fit(ratio, direction[present], standard[present])
        fixed, local, flat = [], [], []
        for split in grouped:
            learn, held = present & (group != split), present & (group == split)
            fitted, _ = fit(source[learn] / nadir[learn], direction[learn], standard[learn])
            fixed.extend(abs(source[held] - nadir[held] * evaluate_ratio(HLS_FIXED, direction[held], standard[held])))
            local.extend(abs(source[held] - nadir[held] * evaluate_ratio(fitted, direction[held], standard[held])))
            flat.extend(abs(source[held] - nadir[held]))
            candidates = np.flatnonzero(held)
            if candidates.size == 2:
                first, second = candidates
                actual_day = dates[first, row, col]
                if actual_day == dates[second, row, col] and platform[first] != platform[second]:
                    errors = [abs(source[first] - source[second] * evaluate_ratio(coeff, direction[first], direction[second]))
                              for coeff in (HLS_FIXED, fitted, [0., 0.])]
                    paired_actual_dates[date.fromordinal(int(actual_day)).isoformat()].append(errors)
        values = {k: fmean(r) for k, r in zip(method, (fixed, local, flat), strict=True)}
        for k in method:
            method[k].append(values[k])
        parity = np.isin(group, grouped[::2])
        two_fits = [fit(source[m] / nadir[m], direction[m], standard[m])[0].tolist() for m in (present & parity, present & ~parity)]
        cells.append({"row": row, "column": col, "n_actual_acquisitions": n, "n_composite_groups": len(grouped),
                      "view_zenith_deg_min_max": [float(zenith[present].min()), float(zenith[present].max())],
                      "design_singular_values": singular.tolist(), "geo_and_vol_relative_to_iso": full.tolist(),
                      "independent_alternating_composite_group_parameter_fits": two_fits,
                      "held_one_composite_group_mae": values})
    direct = {day: {"n_native_pairs": len(records), "directional_nir_mae": dict(zip(method, np.mean(records, axis=0).tolist(), strict=True))}
              for day, records in sorted(paired_actual_dates.items())}
    return {"status": "physical_coefficients_estimated" if cells else "insufficient_angle_and_exact_day_support",
            "frame": {"shape": list(frame[0]), "transform": list(frame[1]), "crs": frame[2].to_wkt()},
            "directional_records": len(acquisitions), "cells": cells, "matched_per_record": [int(np.isfinite(v).sum()) for v in packed["nbar"]],
            "mean_cell_heldout_mae": {name: fmean(v) for name, v in method.items() if v},
            "crossvalidated_actual_same_day_terra_aqua_pairs": direct}


def fit_observations():
    plan, direction, nadir = map(trial.inputs.read, (modis.PLAN, modis.DIRECTIONAL, modis.NBAR))
    for expected in (direction, nadir):
        verify_source(modis.PLAN, expected["plan_sha256"])
    all_areas = []
    for area in plan["selected"]:
        a = area["area"]
        views, frame = observed([r for r in direction["records"] if r["area"] == a], [r for r in nadir["records"] if r["area"] == a])
        stats = area | diagnose(views, frame)
        all_areas.append(stats)
        print(a, stats["status"], len(stats["cells"]), stats.get("mean_cell_heldout_mae"), flush=True)
    write_json(MODIS_FIT, {"scope": "independently observed Terra and Aqua MODIS reflectance, before the Landsat/MSI target dates",
                           "method": "Ross-Li fit to observed directional MODIS over actual-date NBAR at local solar noon",
                           "official_hls_b8a_relative_kernels": HLS_FIXED.tolist(),
                           "code_sha256": checksum(Path(__file__)),
                           "source_manifest_sha256": {f.relative_to(ROOT).as_posix(): checksum(f) for f in (modis.PLAN, modis.DIRECTIONAL, modis.NBAR)},
                           "areas": all_areas})


def hls_geometry(case, fitted):
    pixels, frame, missing = read_native(case)
    if missing:
        raise ValueError("The inherited official paired HLS data lack an angular layer")
    grid = fitted["frame"]
    layers = np.full((*grid["shape"], 2), np.nan)
    independent = np.full((*grid["shape"], 2, 2), np.nan)
    for c in fitted["cells"]:
        key = c["row"], c["column"]
        layers[key] = c["geo_and_vol_relative_to_iso"]
        independent[key] = c["independent_alternating_composite_group_parameter_fits"]
    geo = Affine(*grid["transform"][:6]), CRS.from_wkt(grid["crs"])

    def on_hls(values):
        return np.stack([remap(values[..., k], *geo, *frame, Resampling.nearest) for k in range(2)], axis=-1)

    geometry = [np.stack(kernels(pixels[side, "SZA"], pixels[side, "VZA"], pixels[side, "SAA"] - pixels[side, "VAA"]), axis=-1)
                for side in ("s", "l")]
    return on_hls(layers), np.nanmedian(layers, axis=(0, 1)), [on_hls(independent[..., i, :]) for i in range(2)], geometry, frame


def reference_only(before, after, target):
    initial = target - before
    correction = after - before
    moved = abs(correction) > 1e-12
    if not moved.any():
        return {"best_true_receiver_fraction_of_given_physical_correction": 0., "best_fixed_fraction_mae_gain": 0.,
                "best_pixelwise_0_to_1_fraction_mae_gain": 0., "correction_in_right_direction_fraction": None}
    points = initial[moved] / correction[moved]
    index = np.argsort(points)
    magnitudes = np.cumsum(abs(correction[moved][index]))
    fraction = float(np.clip(points[index[np.searchsorted(magnitudes, .5 * magnitudes[-1])]], 0., 1.))
    ideal = np.clip(target, np.minimum(before, after), np.maximum(before, after))
    return {"best_true_receiver_fraction_of_given_physical_correction": fraction,
            "best_fixed_fraction_mae_gain": float(np.mean(abs(initial) - abs(initial - fraction * correction))),
            "best_pixelwise_0_to_1_fraction_mae_gain": float(np.mean(abs(initial) - abs(target - ideal))),
            "correction_in_right_direction_fraction": float(np.mean(initial[moved] * correction[moved] > 0.))}


def replay(case, expected, receipt, quality, fitting):
    captured = []

    def keep(predicted, truth):
        captured.append((predicted, truth))
        return metrics(predicted, truth)

    def only_baseline(_, prepared, *unused):
        return {original.SHARP: prepared}, {}

    with patch.multiple(original, prepared_variants=only_baseline, FILTERS=(), metrics=keep):
        registers, _ = original.scene(case, expected, receipt, quality, None)
    local, median, paired, (sentinel_angles, landsat_angles), frame = hls_geometry(case, fitting)
    reference_factors = evaluate_ratio(HLS_FIXED, landsat_angles, sentinel_angles)

    def log_ratio(parameters):
        factors = evaluate_ratio(parameters, landsat_angles, sentinel_angles) / reference_factors
        return np.log(np.where(np.isfinite(factors) & (factors > 0.), factors, np.nan))

    ratios = {name: log_ratio(parameters) for name, parameters in (("local", local), ("site_average", median))}
    local_pair = [log_ratio(p) for p in paired]
    _, truth, original_frame, _, _, receiving, *_ = original.AREA.prepare_transfer(case, receipt["offsets"][original.P.geometry.PAN])
    if frame != original_frame:
        raise ValueError("The independently measured angular correction changed HLS pixel coordinates")
    use, _ = original.TEMPORAL.registration.anchor_support(quality)
    y, x = np.indices(frame[0])
    quadrants = 2 * (y >= frame[0][0] // 2) + (x >= frame[0][1] // 2)
    collection, coords, values = [], [], []
    order = list(registers["overlap_folds"][0]["limited_donor_scores"]["32"])
    for group, block in enumerate(registers["overlap_folds"]):
        q = block["quadrant"]
        here = quadrants == q
        hold = here & receiving
        training = receiving & (ndimage.distance_transform_edt(~here, sampling=30.) >= 600.)
        eligible = original.PROCESS.thin(training, 8)
        indexes = original.PROCESS.space_filling_indices(eligible, 32)
        ties = tuple(a[indexes] for a in eligible)
        parts = captured[group * len(order):(group + 1) * len(order)]
        estimates = {name: r[0] for name, r in zip(order, parts, strict=True)}
        actual = truth[hold]
        for _, witnessed in parts:
            np.testing.assert_array_equal(witnessed, actual)
        support, leverage, limits = {}, {}, {}
        for name, field in ratios.items():
            finite_donor = np.isfinite(field[ties])
            finite_receiver = np.isfinite(field[hold])
            center = float(np.median(field[ties][finite_donor])) if finite_donor.any() else None
            transfer = np.where(finite_receiver, field[hold] - center, 0.) if center is not None else np.zeros(len(actual))
            support[name] = [int(finite_donor.sum()), int(finite_receiver.sum())]
            for branch in BRANCHES:
                prediction = estimates[branch].copy()
                prediction[:, 1] = np.clip(prediction[:, 1] * np.exp(transfer), .00005, 1.)
                label = f"{branch}_plus_{name}_modis_brdf"
                estimates[label] = prediction
                leverage[label] = float(np.mean(abs(prediction[:, 1] - estimates[branch][:, 1])))
                limits[label] = reference_only(estimates[branch][:, 1], prediction[:, 1], actual[:, 1])
        mutually_valid = hold & np.isfinite(local_pair[0] + local_pair[1])
        sampled = [a[mutually_valid] for a in local_pair]
        correlation = float(np.corrcoef(*sampled)[0, 1]) if all(len(a) >= 2 and np.std(a) > 1e-12 for a in sampled) else None
        repeats = {"n": int(mutually_valid.sum()), "angular_correction_correlation": correlation}
        rr, cc = np.where(hold)
        keep_cells = use[hold]
        east, north = frame[1] * (cc[keep_cells] + .5, rr[keep_cells] + .5)
        coords.append(np.floor(np.column_stack((east, north)) / 30.).astype(np.int64))
        values.append(np.column_stack((original.TEMPORAL.nirv(actual), *(original.TEMPORAL.nirv(a) for a in estimates.values())))[keep_cells])
        collection.append({"quadrant": q, "n": len(actual), "limited_donor_scores": {"32": {n: metrics(a, actual) for n, a in estimates.items()}},
                           "n_modis_supported_donors_and_receivers": support, "mean_possible_abs_nir_adjustment": leverage,
                           "diagnostic_only_using_held_receivers": limits, "repeatability_with_disjoint_modis_composite_groups": repeats})
    coordinates = np.concatenate(coords)
    plane = {"keys": coordinates[:, 0] * 1000000 + coordinates[:, 1], "coordinates": coordinates,
             "values": np.concatenate(values), "crs": frame[2].to_wkt()}
    return registers | {"overlap_folds": collection}, plane


def test_hls():
    capture = trial.inputs.read(MODIS_FIT)
    for path, expected in capture["source_manifest_sha256"].items():
        verify_source(ROOT / path, expected)
    known = trial.inputs.read(trial.OUT)
    cases, geometry, masks, endpoints, past = [trial.inputs.by_date(d[k]) for d, k in (
        (trial.inputs.read(trial.inputs.INPUTS), "dates"), (trial.inputs.read(trial.measured.OUT), "dates"),
        (trial.inputs.read(trial.inputs.quality.OUT), "records"), (trial.inputs.read(trial.inputs.SWITCH_INPUTS), "dates"), (known, "dates"))]
    observed_sites, intervals = [], []
    for book in capture["areas"]:
        if not book["cells"]:
            continue
        key = book["area"], book["hls_day"]
        report, plane = replay(cases[key], past[key], geometry[key], masks[key], book)
        observed_sites.append(report)
        print(*key, "HLS spatial product", len(report["overlap_folds"]), flush=True)
        names = list(report["overlap_folds"][0]["limited_donor_scores"]["32"])
        row = next(i for i in known["intervals"] if (i["area"], i["sentinel_day"]) == key)
        other = next(d for d in row["dates"] if d != key[1])
        intervals.append(original.change(endpoints[key[0], other], plane, row, names))
    write_json(HLS_TEST, {"scope": "real HLS post-disclosure diagnostic, two angularly selected dates, no local coefficients trained with HLS",
                          "modis_estimates_sha256": checksum(MODIS_FIT), "hls_frozen_scores_sha256": checksum(trial.OUT),
                          "dates": observed_sites, "switch_intervals": intervals,
                          "sources_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in (
                              trial.inputs.INPUTS, trial.measured.OUT, trial.inputs.quality.OUT, trial.inputs.SWITCH_INPUTS, Path(__file__))}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "test"))
    {"fit": fit_observations, "test": test_hls}[cli.parse_args().stage]()
