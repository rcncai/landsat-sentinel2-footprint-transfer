"""Score the frozen independent real-PAN panel and the observed NIRv switches."""

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import hls_v6_area_average_attribution as factors
import hls_v6_area_native_fresh_execution as fresh
import hls_v6_blend_area_footprint as area
import hls_v6_prospective_geometry_scoring as scorer
import hls_v6_prospective_switch_scoring as temporal
import hls_v6_sedoo_pan_cohort as cohort
import hls_v6_sedoo_pan_geometry as geometry
import hls_v6_sedoo_pan_optical as data
import hls_v6_sedoo_pan_switch_eligibility as switch
from hls_v5_products import checksum
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import ROOT, write_json
from scientific_replay import verify_source


OUT = data.BASE / "FROZEN_PRODUCT_RESULTS.json"
LOCK = data.BASE / "PRODUCT_SCORE_IMPLEMENTATION.json"
ORIGINAL_EVALUATE = scorer.evaluate
DISPLACEMENT_CONTROLS = {
    "whole_area_visible_30m_displacement": geometry.VISIBLE,
    "whole_area_swir1_displacement": geometry.SWIR,
    "whole_area_equal_mean_swir1_visible_displacement": geometry.MEAN,
}


def verify_sources():
    pinned = (data.PLAN, data.LOCK, data.INPUTS, data.PAN, data.ENDPOINTS, geometry.OUT, geometry.LANDSAT,
              geometry.wrs.OUT, cohort.QUALITY, switch.OUT, Path(__file__), Path(geometry.__file__),
              Path(scorer.__file__), Path(temporal.__file__), Path(factors.__file__))
    inputs = {p.relative_to(ROOT).as_posix(): checksum(p) for p in pinned}
    if not LOCK.exists():
        write_json(LOCK, {"files_sha256": inputs, "registered_utc": datetime.now(timezone.utc).isoformat(),
                          "effect": "All spectral predictions use the fixed 32 donors and the registered PAN receiver support",
                          "fallback": "An alternative with nonfinite input coefficients on the registered support uses the same full PAN product for that date"})
    for name, digest in json.loads(LOCK.read_bytes())["files_sha256"].items():
        verify_source(ROOT/name, digest)


def predictions(case, row, direction, reference_receivers):
    prepared = area.prepare_transfer(case, direction)
    masks = [a for half in prepared[6] for a in half] + [a for half in prepared[10] for a in half]
    if not all(np.isfinite(variables[reference_receivers]).all() for variables in masks):
        return None
    fixed = (*prepared[:5], reference_receivers, *prepared[6:])
    with patch.object(area, "prepare_transfer", return_value=fixed):
        return [(fold["quadrant"], values, truth) for fold, _, values, truth, _ in factors.replay_products(case, row, direction)]


def evaluate(case, alignment, spectrum, identity, plan):
    directions = alignment["directions"]
    common_controls = set(plan["strongest_same_information_controls"]) - (set(DISPLACEMENT_CONTROLS) | set(fresh.FACTOR_CONTROLS.values()))
    base = ORIGINAL_EVALUATE(case, alignment, spectrum, identity, plan | {"strongest_same_information_controls": sorted(common_controls)})
    if not base["overlap_folds"]:
        return base
    original = area.prepare_transfer(case, directions)
    receiver = original[5]
    by_quadrant = {row["quadrant"]: row["limited_donor_scores"]["32"] for row in base["overlap_folds"]}
    baseline = predictions(case, base, directions, receiver)
    if baseline is None:
        raise ValueError("The registered PAN model has incomplete input on its original scoring support")
    for q, values, target in baseline:
        scores = by_quadrant[q]
        scorer.area.recompare(scores[area.AREA_MEASURED], scorer.swir.metrics(values[7], target))
        scores.update({name: scorer.swir.metrics(values[index], target) for index, name in fresh.FACTOR_CONTROLS.items()})
    fallbacks = []
    for name, label in DISPLACEMENT_CONTROLS.items():
        result = predictions(case, base, alignment["independent_directions"][label], receiver)
        if result is None:
            fallbacks.append(name)
            for scores in by_quadrant.values():
                scores[name] = scores[area.AREA_MEASURED]
        else:
            for quadrant, values, target in result:
                by_quadrant[quadrant][name] = scorer.swir.metrics(values[7], target)
    return base | {"alternative_displacement_fallbacks": fallbacks}


def read(path):
    return json.loads(path.read_bytes())


def run():
    if OUT.exists():
        raise FileExistsError("Keep the first unrevised independent outcome")
    verify_sources()
    original = read(data.PLAN)
    plan = original | {"strongest_same_information_controls": original["same_input_controls"]}
    measured = read(geometry.OUT)
    verify_source(data.INPUTS, measured["optical_inputs_sha256"])
    verify_source(switch.OUT, read(data.ENDPOINTS)["switch_registration_sha256"])
    cases, quality, endpoints, all_offsets = ({(r["area"], r["day"]): r for r in item} for item in (
        read(data.INPUTS)["dates"], read(cohort.QUALITY)["records"], read(data.ENDPOINTS)["dates"], measured["dates"]))
    registered = {(r["area"], r["day"]) for records in plan["sites"].values() for r in records}
    spectra = pd.read_csv(scorer.route.REFERENCE)
    observed, omitted, held = [], [], {}
    manifest = {}
    for k in sorted(registered):
        case = cases.get(k)
        position = all_offsets.get(k)
        if case is None or position is None or position["status"] != "scored_geometry":
            omitted.append({"area": k[0], "day": k[1], "reason": "insufficient_verified_raw_source_or_geometry"})
            continue
        pan, green, directions = position["panchromatic"], position["sentinel_visible"], position["offsets"]
        manifests = (*with_asset_receipts(case), *pan.values(), green)
        for item in manifests:
            verify_source(ROOT/item["path"], item["sha256"])
        manifest[":".join(k)] = {item["path"]: item["sha256"] for item in manifests}
        matching = {"directions": directions[geometry.PAN], "independent_directions": directions, "pan": pan, "green": green}

        def capture(case, alignment, spectra, identity, plan):
            measured = evaluate(case, alignment, spectra, identity, plan)
            observed.append(measured)
            return measured

        with patch.object(scorer, "evaluate", capture):
            issued = temporal.scene(case, matching, spectra, {"area": k[0], "site": k[0], "day": k[1]}, plan,
                                    temporal.registration.anchor_support(quality[k]))
        if issued is not None:
            held[k] = issued
        else:
            omitted.append({"area": k[0], "day": k[1], "reason": "insufficient_fixed_quadrant_or_donor_support"})
        print(*k, len(observed[-1]["overlap_folds"]), flush=True)

    intervals = []
    absent = []
    for a, group in read(switch.OUT)["site_summary"].items():
        for pair in group["selected_nonoverlapping_intervals"]:
            anchor, partner = pair["switch_day"], pair["l30_only_day"]
            entry = {"area": a, "dates": sorted((anchor, partner)), "sentinel_day": anchor}
            optical_input, endpoint = held.get((a, anchor)), endpoints[a, partner]
            if optical_input is None or any(r["status"] != "ok" for r in endpoint["layers"]):
                absent.append(entry | {"reason": "missing_frozen_anchor_or_landsat_endpoint"})
                continue
            independent = temporal.reference.observation(endpoint["layers"], temporal.registration.l30_support(
                {"layers": endpoint["quality_layers"]}))
            early = anchor < partner
            first, last = (optical_input, independent) if early else (independent, optical_input)
            result = temporal.change(first, last, plan, sentinel_first=early, sentinel_last=not early)
            if result is None:
                absent.append(entry | {"reason": "no_common_90m_support"})
            else:
                intervals.append(entry | result)
    stats = scorer.summarize(observed, plan)
    changes = temporal.summary(intervals, plan)
    write_json(OUT, {"scope": "initial independent product estimates with actual SEDOO PAN pixels",
                     "registration_sha256": checksum(LOCK), "product_plan_sha256": checksum(data.PLAN), "source_hashes": manifest,
                     "same_day": stats, "actual_nirv_switch": changes, "dates": observed, "intervals": intervals,
                     "excluded_dates": omitted, "excluded_intervals": absent})
    print(stats["checks"], changes.get("n_by_area"), changes.get("stable_mae_improvement"), flush=True)


if __name__ == "__main__":
    run()
