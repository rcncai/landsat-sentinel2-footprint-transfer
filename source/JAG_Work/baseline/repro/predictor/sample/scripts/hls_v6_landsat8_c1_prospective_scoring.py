"""Evaluate the frozen covariance candidate and the complete same-input comparison."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import ndimage

import hls_v6_landsat8_c1_external_inputs as inputs
import hls_v6_sedoo_pan_product as previous
import hls_v6_sedoo_pan_resolution_attribution as scales
import hls_v6_sedoo_pan_swir_radiometry as radiometry
from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
from hls_v6_sedoo_pan_replay import selected_intervals
from scientific_replay import verify_source


REPLAY = inputs.BASE / "PRE_FROZEN_DEVELOPMENT_REPLAY.json"
PRIMARY = radiometry.COVARIANCE_WEIGHTED
EXTRA_OFFSETS = scales.ADDITIONS
EXTRA_RADIOMETRY = (*radiometry.NEW_METHODS, radiometry.BOUNDED_GEOMETRY, radiometry.PLAIN_GEOMETRY, radiometry.ALTERNATE_GEOMETRY)


def proposed_comparators():
    baseline = inputs.read(previous.data.PLAN)["same_input_controls"]
    return sorted({*baseline, previous.area.AREA_MEASURED, *EXTRA_OFFSETS, *EXTRA_RADIOMETRY})


def evaluate(case, aligned, spectra, identity, plan):
    spectral_methods = {PRIMARY, *EXTRA_RADIOMETRY}
    original = previous.area.AREA_MEASURED
    baseline = [name for name in plan["strongest_same_information_controls"] if name not in spectral_methods | {original}]
    baseline_plan = plan | {"candidate": original, "strongest_same_information_controls": baseline}
    with patch.dict(previous.DISPLACEMENT_CONTROLS, EXTRA_OFFSETS):
        row = previous.evaluate(case, aligned, spectra, identity, baseline_plan)
    if not row["overlap_folds"]:
        return row
    fallback = scales.MATCHED in row["alternative_displacement_fallbacks"]
    if fallback:
        for fold in row["overlap_folds"]:
            registered = fold["limited_donor_scores"]["32"]
            registered.update({method: registered[original] for method in spectral_methods})
        return row | {"radiometric_fallback_to_original_15m": True}

    source = aligned["independent_directions"]
    matched = source[previous.geometry.physical.DEGRADED]
    alternate = source[previous.geometry.SWIR]
    _, truth, frame, zero, _, receiver, *_ = previous.area.prepare_transfer(case, aligned["directions"])
    raw = previous.area.prepare_transfer(case, matched)
    official = raw[0]
    swir = radiometry.shortwave(case, frame)
    measured, visible = radiometry.pan.synchronized_pan(case, frame, aligned["pan"], aligned["green"], matched)
    _, other_visible = radiometry.pan.synchronized_pan(case, frame, aligned["pan"], aligned["green"], alternate)
    y, x = np.indices(frame[0])
    partition = 2 * (y >= frame[0][0] // 2) + (x >= frame[0][1] // 2)

    for fold in row["overlap_folds"]:
        q = fold["quadrant"]
        local = partition == q
        receiving = local & receiver
        outside = receiver & (ndimage.distance_transform_edt(~local, sampling=30.) >= 600.)
        anchors = radiometry.transfer.thin(outside, 8)
        positions = radiometry.transfer.space_filling_indices(anchors, 32)
        ties = tuple(axis[positions] for axis in anchors)
        weight = 1. / (1. + (((zero[ties] - official[ties]) / [.003, .010]) ** 2).mean(axis=1))
        model, remaining, groups = radiometry.donor_predictions(raw, q, ties, weight, truth[ties], receiving)
        target = truth[receiving]
        registered = fold["limited_donor_scores"]["32"]
        previous.scorer.area.recompare(previous.scorer.swir.metrics(model, target), registered[scales.MATCHED])
        movement = matched[q // 2]["measurement_shift_row_col_metres"]
        different = alternate[q // 2]["measurement_shift_row_col_metres"]
        signals, independent, swir2 = radiometry.observations(measured, visible[q // 2], swir, movement, frame, outside, receiving)
        extra, geometry = radiometry.separate_geometry(signals, swir2, swir, visible[q // 2], other_visible[q // 2], movement,
                                                      different, frame, outside, receiving)
        signals |= extra
        signals[PRIMARY], weights = radiometry.minimum_variance_common_mode(signals, outside)
        calibrated = radiometry.corrections(model, signals, remaining, ties, receiving, weight, groups)
        if calibrated.keys() != spectral_methods:
            raise ValueError("Radiometric alternatives do not cover the complete registered comparison")
        for method, bands in calibrated.items():
            registered[method] = previous.scorer.swir.metrics(bands, target)
        fold["measured_radiometry"] = {"visible_weight": weights["visible_weight"],
                                       "training_n": weights["n_non_receiver_observations"],
                                       "independent_swir2": independent, "geometry_partition": geometry,
                                       "n_radiometry_observations_on_receivers": int(np.isfinite(signals[PRIMARY][receiving]).sum())}
    return row | {"radiometric_fallback_to_original_15m": False}


def issue(case, position, qa, spectra, plan, *, evaluator=evaluate):
    methods = position["offsets"]
    aligned = {"directions": methods[previous.geometry.PAN], "independent_directions": methods,
               "pan": position["panchromatic"], "green": position["sentinel_visible"]}
    identity = {"area": case["area"], "site": case["area"], "day": case["day"]}
    records = []

    def collect(case, aligned, spectra, identity, plan):
        row = evaluator(case, aligned, spectra, identity, plan)
        records.append(row)
        return row

    with patch.object(previous.scorer, "evaluate", collect):
        result = previous.temporal.scene(case, aligned, spectra, identity, plan, previous.temporal.registration.anchor_support(qa))
    return records[0], result


def change(scene, endpoint, anchor, other, plan):
    reference = previous.temporal.reference.observation(endpoint["layers"], previous.temporal.registration.l30_support(
        {"layers": endpoint["quality_layers"]}))
    first, last = (scene, reference) if anchor < other else (reference, scene)
    return first, last, previous.temporal.change(first, last, plan, sentinel_first=anchor < other, sentinel_last=anchor > other)


def development_replay():
    prior = inputs.read(previous.OUT)
    existing = inputs.read(radiometry.COVARIANCE_OUT)
    verify_source(previous.OUT, existing["freeze_sha256"])
    base_plan = inputs.read(previous.data.PLAN)
    plan = base_plan | {"candidate": PRIMARY, "strongest_same_information_controls": proposed_comparators()}
    index = lambda path, key: inputs.by_date(inputs.read(path)[key])
    cases, measured, quality, endpoints = (index(*p) for p in ((previous.data.INPUTS, "dates"), (previous.geometry.OUT, "dates"),
                                                                (previous.cohort.QUALITY, "records"), (previous.data.ENDPOINTS, "dates")))
    old_space = inputs.by_date(existing["dates"])
    old_time = {(r["area"], *r["dates"]): r for r in existing["intervals"]}
    spectra = pd.read_csv(previous.scorer.route.REFERENCE)
    proof = []
    for pair in selected_intervals(prior, base_plan):
        area, anchor = pair["area"], pair["sentinel_day"]
        key = area, anchor
        for path, digest in prior["source_hashes"][":".join(key)].items():
            verify_source(ROOT / path, digest)
        row, output = issue(cases[key], measured[key], quality[key], spectra, plan)
        for left, right in zip(row["overlap_folds"], old_space[key]["overlap_folds"], strict=True):
            if (left["quadrant"], left["n"]) != (right["quadrant"], right["n"]):
                raise ValueError("The pooled trial changed original calibration or evaluation support")
            for method, score in right["limited_donor_scores"]["32"].items():
                previous.scorer.area.recompare(left["limited_donor_scores"]["32"][method], score)
        other = next(day for day in pair["dates"] if day != anchor)
        _, _, application = change(output, endpoints[area, other], anchor, other, plan)
        prior_switch = old_time[area, *pair["dates"]]
        if prior_switch["n_90m_cells"] != application["n_90m_cells"]:
            raise ValueError("The prospective implementation changed the known interval support")
        for method, score in prior_switch["scores"].items():
            previous.temporal.verify_scores(application["scores"][method], score)
        proof.append({"area": area, "day": anchor, "verified_quadrants": len(row["overlap_folds"]),
                      "n_90m_cells": prior_switch["n_90m_cells"], "full_registered_method_count": len(application["scores"])})
        print(proof[-1], flush=True)
    inputs.BASE.mkdir(exist_ok=True)
    write_json(REPLAY, {"scope": "development scenes only before evaluation of new data", "previous_development_sha256": checksum(radiometry.COVARIANCE_OUT),
                        "current_code_sha256": checksum(Path(__file__)), "new_targets_scored": 0, "dates": proof})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    development_replay()
