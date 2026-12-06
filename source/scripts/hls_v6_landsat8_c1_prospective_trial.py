"""Freeze, acquire and score the real two-region Landsat 8 HLS confirmation."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd

import hls_v6_landsat8_c1_external_inputs as inputs
import hls_v6_landsat8_c1_prospective_geometry as measured
import hls_v6_landsat8_c1_prospective_scoring as new_method
import hls_v6_prospective_switch_inputs as partners
from hls_v5_products import checksum
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


OUT = inputs.BASE / "FIRST_INDEPENDENT_PRODUCT_SCORES.json"
PROTOCOL = RESULTS / "PAN_AREA_LANDSAT8_C1_PROSPECTIVE_PROTOCOL.md"
PRIOR = new_method.previous
METADATA = (inputs.source_plan.PLAN, inputs.source_plan.TIES, inputs.aligned_pan.OUT, inputs.quality.OUT,
            inputs.native_ties.OUT, inputs.MSI, inputs.MSI_RECOVERED, new_method.REPLAY, PRIOR.data.PLAN,
            new_method.radiometry.COVARIANCE_OUT, PROTOCOL, PRIOR.scorer.route.REFERENCE,
            ROOT / "GOAL_V6.md", ROOT / "GOAL_V6_1.md")


def paths_of_executed_project_code():
    directory = (ROOT / "scripts").resolve()
    used = {Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file:
            path = Path(file).resolve()
            if path.suffix == ".py" and path.is_relative_to(directory):
                used.add(path)
    return used


def freeze():
    if any(path.exists() for path in (inputs.PLAN, inputs.INPUTS, inputs.SWITCH_INPUTS, measured.OUT, OUT, inputs.DATA / "hls")):
        raise FileExistsError("The declarations precede access to the new receiver reflectance")
    proof = inputs.read(new_method.REPLAY)
    verify_source(Path(new_method.__file__), proof["current_code_sha256"])
    comparators = new_method.proposed_comparators()
    method_count = 2 + len(comparators) + len(PRIOR.temporal.PRIOR_GATED)
    if len(proof["dates"]) != 2 or any(r["full_registered_method_count"] != method_count for r in proof["dates"]):
        raise ValueError("An actual two-region replay with all registered comparison methods is required")
    blind = inputs.read(inputs.source_plan.PLAN)
    msi = inputs.read(inputs.MSI_RECOVERED)
    verify_source(inputs.source_plan.PLAN, msi["source_cohort_sha256"])
    atlas, hls_receipts = inputs.hls_catalogues()
    rows = list(inputs.registration_records())
    if len(rows) != sum(msi["native_companions"].values()):
        raise ValueError("The exact native Sentinel-2 companion is still missing")
    if any(r[k] not in atlas for r in rows for k in ("landsat", "sentinel")):
        raise ValueError("The frozen official HLS sources are no longer in the archive inventory")
    optical_receipts = {r["catalogue"]: r["sha256"] for r in msi["dates"]}
    for r in msi["dates"]:
        if verification := r.get("non_target_green_radiometric_check"):
            for name in ("hls_original_green", "provider_boa_green"):
                layer = verification[name]
                optical_receipts[layer["path"]] = layer["sha256"]
    pan = inputs.read(inputs.aligned_pan.OUT)["dates"]
    pan_hashes = {v["path"]: v["sha256"] for x in pan for v in (x["p_bands"], x["p_mask"])}
    files = blind["source_receipts_sha256"] | hls_receipts | optical_receipts | pan_hashes
    files |= {p.relative_to(ROOT).as_posix(): checksum(p) for p in {*METADATA, *paths_of_executed_project_code()}}
    for name, digest in files.items():
        verify_source(ROOT / name, digest)
    old = inputs.read(PRIOR.data.PLAN)
    criteria = {k: old[k] for k in ("baseline_official", "ndvi_gain_over_official", "ndvi_noninferiority_margin", "nir_date_win_fraction",
                                    "min_dates_per_region", "desired_dates_per_region", "donor_budget",
                                    "maximum_gap_days_for_temporal_application", "pan_photometric_input_trigger")}
    sites = {a: [r | {"center_lon_lat": p} for r in rows if r["area"] == a] for a, p in blind["centers"].items()}
    plan = criteria | {"scope": "independent actual Landsat 8 two-region confirmation with prospective targets held out",
                       "candidate": new_method.PRIMARY, "strongest_same_information_controls": comparators,
                       "centers": blind["centers"], "sites": sites, "files_sha256": files,
                       "freeze_utc": datetime.now(timezone.utc).isoformat(), "new_optical_scores_at_freeze": 0}
    write_json(inputs.PLAN, plan)
    print(checksum(inputs.PLAN), {a: len(rows) for a, rows in sites.items()}, len(PRIOR.temporal.methods(plan)), "scores at freeze 0", flush=True)


def collect_endpoints():
    inputs.verified_plan()
    if inputs.SCORE_LOCK.exists():
        raise FileExistsError("Numerical inputs have already been locked")
    with patch.multiple(partners, PLAN=inputs.source_plan.PLAN, OUT=inputs.SWITCH_INPUTS, DATA=inputs.DATA / "switch_l30"):
        with patch.object(partners.intervals, "OUT", inputs.source_plan.TIES):
            partners.run(False)


def file_receipts(cases, geometry, review):
    case_assets = {}
    for case in cases:
        if case["status"] != "ok":
            continue
        key = case["area"], case["day"]
        parts = (*with_asset_receipts(case), *case["native_oli"]["layers"], case["raw_native_assets"]["B03"])
        if geometry[key]["status"] == "scored_geometry":
            point = geometry[key]
            parts += (*point["panchromatic"].values(), *point["native_visible_geometry_receipts"].values())
        case_assets[":".join(key)] = {r["path"]: r["sha256"] for r in parts}
    for row in review:
        key = f"{row['area']}:{row['day']}"
        case_assets[key] = {r["path"]: r["sha256"] for r in (*row["layers"], *row["quality_layers"]) if r["status"] == "ok"}
    for group in case_assets.values():
        for file, digest in group.items():
            verify_source(ROOT / file, digest)
    return case_assets


def scoring_inputs():
    original = inputs.read(inputs.INPUTS)
    offsets = inputs.read(measured.OUT)
    companions = inputs.read(inputs.SWITCH_INPUTS)
    verify_source(inputs.PLAN, original["freeze_sha256"])
    verify_source(inputs.PLAN, offsets["freeze_sha256"])
    verify_source(inputs.INPUTS, offsets["numerical_optical_sha256"])
    verify_source(inputs.source_plan.TIES, companions["switch_registration_sha256"])
    dates, geom, endpoints = map(inputs.by_date, (original["dates"], offsets["dates"], companions["dates"]))
    if geom.keys() != dates.keys():
        raise ValueError("A frozen date was added or dropped between optical and geometry stages")
    files = file_receipts(original["dates"], geom, companions["dates"])
    count = len({p for r in files.values() for p in r})
    protected = (inputs.PLAN, inputs.INPUTS, measured.OUT, inputs.SWITCH_INPUTS, inputs.source_plan.TIES)
    return dates, geom, endpoints, {"files_sha256": {n.relative_to(ROOT).as_posix(): checksum(n) for n in protected},
                                   "input_sha256_by_time_and_region": files, "n_unique_scoring_assets_hashed": count}


def score():
    if OUT.exists():
        raise FileExistsError(OUT)
    plan = inputs.verified_plan()
    ready, geometry, endpoints, evidence = scoring_inputs()
    if inputs.SCORE_LOCK.exists():
        if inputs.read(inputs.SCORE_LOCK) != evidence:
            raise ValueError("The numerical input lock changed")
    else:
        write_json(inputs.SCORE_LOCK, evidence)
    quality = inputs.by_date(inputs.read(inputs.quality.OUT)["records"])
    spectra = pd.read_csv(PRIOR.scorer.route.REFERENCE)
    observed, held, missing = [], {}, []
    for a, group in plan["sites"].items():
        for entry in group:
            day = entry["day"]
            match = geometry[a, day]
            if match["status"] != "scored_geometry":
                missing.append({"area": a, "day": day, "status": match["status"], "reason": match.get("reason")})
                continue
            score, payload = new_method.issue(ready[a, day], match, quality[a, day], spectra, plan)
            observed.append(score)
            if payload is None:
                missing.append({"area": a, "day": day, "status": "insufficient_eligible_common_held_out_support"})
            else:
                held[a, day] = payload
            print(a, day, len(score["overlap_folds"]), flush=True)
    periods, omitted = [], []
    for a, report in inputs.read(inputs.source_plan.TIES)["site_summary"].items():
        for record in report["selected_nonoverlapping_intervals"]:
            anchor, partner = record["switch_day"], record["l30_only_day"]
            endpoint = endpoints[a, partner]
            interval = {"area": a, "dates": sorted((anchor, partner)), "sentinel_day": anchor}
            if (a, anchor) not in held or any(row["status"] != "ok" for row in endpoint["layers"]):
                omitted.append(interval | {"reason": "unavailable preregistered anchor or official endpoint"})
                continue
            _, _, result = new_method.change(held[a, anchor], endpoint, anchor, partner, plan)
            if result is None:
                omitted.append(interval | {"reason": "no common held-out 90 m pixels"})
            else:
                periods.append(interval | result)
    spatial = PRIOR.scorer.summarize(observed, plan)
    application = PRIOR.temporal.summary(periods, plan)
    issued = {"claim_scope": "independent same-day Landsat-referenced consistency and true sensor-switch NIRv change",
              "freeze_sha256": checksum(inputs.PLAN), "scoring_receipt_sha256": checksum(inputs.SCORE_LOCK),
              "same_day": spatial, "actual_nirv_switch": application, "dates": observed, "intervals": periods,
              "omitted_dates": missing, "omitted_intervals": omitted}
    write_json(OUT, issued)
    print(spatial["checks"], application.get("stable_mae_improvement"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = {"freeze": freeze, "collect": inputs.collect, "collect-endpoints": collect_endpoints, "geometry": measured.run, "score": score}
    cli.add_argument("action", choices=tuple(action))
    action[cli.parse_args().action]()
