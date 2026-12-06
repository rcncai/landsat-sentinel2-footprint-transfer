"""Score NIRv changes from the frozen spatial predictions on common 90 m pixels."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import hls_v6_area_geometry_temporal as earlier
import hls_v6_area_temporal_headroom as archive
import hls_v6_area_temporal_pan_trigger as old_brightness
import hls_v6_blend_area_footprint as area
import hls_v6_paired_native_statistics as paired
import hls_v6_pareto_case as product
import hls_v6_pareto_statistics as rules
import hls_v6_prospective_geometry_execution as execution
import hls_v6_prospective_geometry_scoring as spatial
import hls_v6_prospective_hls_receipt_audit as hls_audit
import hls_v6_prospective_switch_inputs as endpoints
import hls_v6_prospective_switch_intervals as registration
import hls_v6_prospective_switch_reference as reference
import hls_v6_support_blend_ablation as blend
from hls_v5_bandpass import ndvi
from hls_v5_products import checksum
from hls_v6_area_nirv_intervals import aggregate_intersection, values_change
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


LOCK = RESULTS / "PAN_AREA_PROSPECTIVE_SWITCH_SCORING_REGISTRATION.json"
OUT = RESULTS / "PAN_AREA_PROSPECTIVE_SWITCH_RESULTS.json"
REPLAY = RESULTS / "PAN_AREA_SWITCH_STRONG_CONTROLS_REPLAY.json"
METRICS = ("mae", "direction_disagreement_fraction")
PRIOR_GATED = {f"triggered_{name}": name for name in old_brightness.CANDIDATES}
point_metrics = product.metrics


def nirv(bands):
    return bands[:, 1] * ndvi(*bands.T)


class PixelMetrics(dict):
    """Carry production predictions alongside their existing scalar metrics."""

    def __init__(self, prediction, truth):
        super().__init__(point_metrics(prediction, truth))
        self.predicted = nirv(np.clip(prediction, .00005, 1.))
        self.truth = nirv(truth)


def methods(plan):
    return (plan["baseline_official"], plan["candidate"], *plan["strongest_same_information_controls"], *PRIOR_GATED)


def scene(case, aligned, spectra, prior, plan, eligible=None):
    # Observe the actual arrays used by the existing scorer, including every frozen control.
    with ExitStack() as context:
        for module in (product, blend, area, spatial.sparse, spatial.swir):
            context.enter_context(patch.object(module, "metrics", PixelMetrics))
        row = spatial.evaluate(case, aligned, spectra, prior, plan)
    if not row["overlap_folds"]:
        return None
    _, actual, grid, _, _, receiver, *_ = area.prepare_transfer(case, aligned["directions"])
    y, x = np.indices(grid[0])
    quadrant = 2*(y >= grid[0][0]//2) + (x >= grid[0][1]//2)
    coordinates, values = [], []
    for fold in row["overlap_folds"]:
        support = receiver & (quadrant == fold["quadrant"])
        truth = nirv(actual[support])
        if truth.size != fold["n"]:
            raise ValueError("The temporal product did not recover the original held-out receivers")
        scores = fold["limited_donor_scores"]["32"]
        selected = {k: scores[k] for k in methods(plan) if k not in PRIOR_GATED}
        selected |= {key: scores[name if row["high_discrepancy"] else area.AREA_NO_WARP]
                     for key, name in PRIOR_GATED.items()}
        for control in selected.values():
            np.testing.assert_array_equal(control.truth, truth)
        if eligible is None:
            keep = np.ones(truth.shape, dtype=bool)
        else:
            mask, frame = eligible
            if frame[:2] != grid[:2] or not registration.same_projected_mapping(frame[2], grid[2].to_wkt()):
                raise ValueError("The prequalified anchor support uses different pixel coordinates")
            keep = mask[support]
        yy, xx = np.where(support)
        east, north = grid[1]*(xx[keep]+.5, yy[keep]+.5)
        coordinates.append(np.floor(np.column_stack((east, north))/30).astype(np.int64))
        values.append(np.column_stack((truth, *(selected[k].predicted for k in methods(plan))))[keep])
        if prior.get("overlap_folds"):
            preceding = next(r for r in prior["overlap_folds"] if r["quadrant"] == fold["quadrant"])
            for name, old in preceding["limited_donor_scores"]["32"].items():
                spatial.area.recompare(scores[name], old)
    xy, bands = np.concatenate(coordinates), np.concatenate(values)
    keys = xy[:, 0]*1_000_000 + xy[:, 1]
    if len(keys) != len(np.unique(keys)) or not np.isfinite(bands).all():
        raise ValueError("A prediction is unavailable on the frozen receiving pixels")
    return {"keys": keys, "coordinates": xy, "values": bands, "crs": grid[2].to_wkt(),
            "triggered_on_anchor": row["high_discrepancy"]}


def change(first, second, plan, *, sentinel_first, sentinel_last):
    a, b, count = aggregate_intersection(first, second)
    if not count:
        return None
    observed = b[:, 0] - a[:, 0]
    predicted = (b[:, 1:] if sentinel_last else b[:, :1]) - (a[:, 1:] if sentinel_first else a[:, :1])
    return {"n_90m_cells": len(observed), "n_30m_pixels": count,
            "median_abs_l30_reference_change": float(np.median(abs(observed))),
            "scores": {name: values_change(column, observed)
                       for name, column in zip(methods(plan), predicted.T, strict=True)}}


def summary(rows, plan):
    with patch.multiple(paired, CANDIDATE=plan["candidate"], METRICS=METRICS):
        result = paired.robust_summary(rows)
    if not rows:
        return result
    point = result["mean_date_scores"]
    strongest = {m: min((k for k in methods(plan) if k not in (plan["baseline_official"], plan["candidate"])),
                        key=lambda k: point[k][m]) for m in METRICS}
    comparisons = result["contrasts_to_primary_method"]
    confirms = {}
    for label, control in (("official", plan["baseline_official"]), ("strongest_same_input", strongest["mae"])):
        # The main application metric is change MAE. Direction disagreement is a secondary measure.
        effect = comparisons[control]["mae"]
        confirms[label] = (effect["average_by_area"].keys() == plan["sites"].keys()
                           and min(effect["average_by_area"].values()) > 0 and rules.supported_gain(effect))
    return result | {"strongest_same_input_per_metric": strongest, "stable_mae_improvement": confirms}


def verify_scores(measured, old):
    np.testing.assert_allclose([measured[k] for k in METRICS], [old[k] for k in METRICS], rtol=0, atol=1e-12)


def replay_archive(limit=None):
    original = json.loads(earlier.OUT.read_bytes())
    brightness = json.loads(old_brightness.OUT.read_bytes())
    saved_photos = {(r["area"], *r["dates"]): r for r in brightness["comparisons"]}
    plan = json.loads(spatial.PLAN.read_bytes())
    intervals = original["scored_intervals"][:limit]
    expected = {(r["area"], d) for r in intervals for d in r["dates"]}
    scenes, source_hashes = {}, {}
    spectra = pd.read_csv(spatial.route.REFERENCE)
    for _, _, cases, geometry, dated in archive.panels():
        for row in dated:
            key = row["area"], row["day"]
            if key not in expected:
                continue
            source = row["site"], row["day"]
            tag = ":".join(source)
            case, pan, green = cases[source], geometry["source_crops"][tag], geometry["green"][tag]
            for layer in (*with_asset_receipts(case), *pan.values(), green):
                verify_source(ROOT/layer["path"], layer["sha256"])
                source_hashes[layer["path"]] = layer["sha256"]
            aligned = {"directions": geometry["measured"][tag], "pan": pan, "green": green}
            scenes[key] = scene(case, aligned, spectra, row, plan)
            print("Archived receivers", *key, len(scenes[key]["keys"]), flush=True)
    if scenes.keys() != expected:
        raise ValueError("The archived sensor-switch comparison requires every original endpoint")
    known = ("official", area.AREA_NO_WARP, spatial.swir.NEUTRAL, spatial.swir.GEOMETRY_HALF,
             spatial.swir.ORDINARY, spatial.swir.PHYSICAL)
    modes = {"both_sentinel": (True, True), "sentinel_to_landsat": (True, False), "landsat_to_sentinel": (False, True)}
    output = {which: [] for which in modes}
    for row in intervals:
        region = row["area"]
        first, last = [scenes[region, d] for d in row["dates"]]
        photo = saved_photos[region, *row["dates"]]
        for name, flags in modes.items():
            result = change(first, last, plan, sentinel_first=flags[0], sentinel_last=flags[1])
            if (result["n_90m_cells"], result["n_30m_pixels"]) != (row["matched_90m_cells"], row["matched_30m_pixels"]):
                raise ValueError("The equal-input comparison did not retain the original temporal support")
            direction = {"sentinel_to_landsat": "switch_when_earlier_date_is_sentinel",
                         "landsat_to_sentinel": "switch_when_later_date_is_sentinel"}.get(name)
            for new, historic in zip(known, earlier.MODELS, strict=True):
                saved = row["estimates"][historic]
                verify_scores(result["scores"][new], saved[direction] if direction else saved)
            for new, historic in PRIOR_GATED.items():
                saved = photo[historic]
                verify_scores(result["scores"][new], saved[direction] if direction else saved)
            output[name].append({"area": region, "dates": row["dates"], **result})
    output["equal_switch_direction"] = [a | {"scores": {method: {m: .5*(score[m]+b["scores"][method][m]) for m in METRICS}
                                                        for method, score in a["scores"].items()}}
                                         for a,b in zip(output["sentinel_to_landsat"], output["landsat_to_sentinel"], strict=True)]
    plan = plan | {"sites": dict.fromkeys(r["area"] for r in intervals)}
    summaries = {name: summary(rows, plan) for name, rows in output.items()}
    for name, item in summaries.items():
        print(name, item["n_dates"], item["strongest_same_input_per_metric"],
              item["mean_date_scores"][plan["candidate"]], flush=True)
    if limit is None:
        write_json(REPLAY, {"scope": "recomputed previously disclosed dates; no new prospective efficacy scores",
                            "input_hashes": source_hashes, "program_sha256": checksum(Path(__file__)),
                            "source_study_sha256": {p.name: checksum(p) for p in (earlier.OUT, old_brightness.OUT)},
                            "registered_named_controls": len(plan["strongest_same_information_controls"]),
                            "temporal_input_only_controls": list(PRIOR_GATED), "intervals": output, "paired": summaries})


def freeze():
    if LOCK.exists() or OUT.exists() or execution.OUT.exists():
        raise FileExistsError("Register the temporal test before any new candidate score is opened")
    selected = json.loads(registration.OUT.read_bytes())
    verify_source(spatial.PLAN, selected["plan_sha256"])
    files = (Path(__file__), execution.LOCK, spatial.PLAN, registration.OUT, endpoints.OUT, hls_audit.OUT,
             reference.OUT, Path(reference.__file__), Path(paired.__file__))
    write_json(LOCK, {"state": "new candidate scores unopened", "files_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in files},
                      "primary": "NIRv change MAE", "secondary": "relative disagreement in the direction of actual change",
                      "selection": "exact registered one-Sentinel intervals and a common L30 reference at both times",
                      "thresholded_controls": PRIOR_GATED})
    print(checksum(LOCK), flush=True)


def prospective():
    for name, digest in json.loads(LOCK.read_bytes())["files_sha256"].items():
        verify_source(ROOT/name, digest)
    with execution.paths():
        fixed = spatial.route.lock()
        pan_receipt, accepted = execution.official_pan(fixed)
        if not accepted:
            print("No registered 15 m PAN arrived; prospective NIRv remains unscored.", flush=True)
            return
        pan_path = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_PAN_ALIGNMENT_INPUTS.json"
        verify_source(execution.intake.OUTPUT, json.loads(pan_path.read_bytes())["official_intake_sha256"])
        with patch.object(spatial.route, "PAN", pan_path):
            _, cases, aligned = spatial.route.cases()
    current = json.loads(execution.OUT.read_bytes())
    if current["freeze_sha256"] != checksum(execution.LOCK) or OUT.exists():
        raise ValueError("The new receiver evaluation must be registered and unique")
    inputs = json.loads(endpoints.OUT.read_bytes())["dates"]
    audit = json.loads(hls_audit.OUT.read_bytes())
    verify_source(execution.HLS, audit["optical_receipt_sha256"])
    plan = json.loads(spatial.PLAN.read_bytes())
    selection = json.loads(registration.OUT.read_bytes())
    verify_source(registration.ANCHORS, selection["anchor_quality_sha256"])
    quality = json.loads(registration.ANCHORS.read_bytes())["records"]
    optical, other, masks, original_pan = ({(r["area"], r["day"]): r for r in source} for source in
                                          (current["dates"], inputs, quality, pan_receipt["dates"]))
    spectra = pd.read_csv(spatial.route.REFERENCE)
    scores, exclusions = [], []
    for region, group in selection["site_summary"].items():
        for row in group["selected_nonoverlapping_intervals"]:
            anchor, other_day = (region, row["switch_day"]), (region, row["l30_only_day"])
            dates = sorted([anchor[1], other_day[1]])
            description = {"area": region, "dates": dates, "sentinel_day": anchor[1], "gap_days": row["gap_days"]}
            prior, landsat = optical[anchor], other[other_day]
            if not prior["overlap_folds"] or any(r["status"] != "ok" for r in landsat["layers"]):
                exclusions.append(description | {"reason": prior.get("exclusion", "no complete receiver or L30 endpoint")})
                continue
            tag = ":".join(anchor)
            for path, digest in current["input_hashes"][tag].items():
                verify_source(ROOT/path, digest)
            execution.verify_landsat_identity(cases[anchor], original_pan[anchor]["pan_record"]["LANDSAT_PRODUCT_ID"])
            geometry = {"directions": aligned["measured"][tag], "pan": aligned["source_crops"][tag], "green": aligned["green"][tag]}
            corrected = scene(cases[anchor], geometry, spectra, prior, plan, registration.anchor_support(masks[anchor]))
            unchanged = reference.observation(landsat["layers"], registration.l30_support({"layers": landsat["quality_layers"]}))
            first_is_sentinel = dates[0] == anchor[1]
            first, last = (corrected, unchanged) if first_is_sentinel else (unchanged, corrected)
            result = change(first, last, plan, sentinel_first=first_is_sentinel, sentinel_last=not first_is_sentinel)
            if result is None:
                exclusions.append(description | {"reason": "insufficient_paired_90m_support"})
            else:
                scores.append(description | {"triggered": corrected["triggered_on_anchor"]} | result)
    report = {"registration_sha256": checksum(LOCK), "same_day_analysis_sha256": checksum(execution.OUT),
              "intervals": scores, "exclusions": exclusions, "paired": summary(scores, plan)}
    write_json(OUT, report)
    print(report["paired"]["n_dates"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("replay-archive", "freeze", "score"))
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    if args.action == "replay-archive":
        replay_archive(args.limit)
    elif args.action == "freeze":
        freeze()
    else:
        prospective()
