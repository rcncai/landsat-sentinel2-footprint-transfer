"""Register and collect the untouched HLS inputs for the independent real-PAN panel."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import hls_v6_area_native_four_region_product as prior
import hls_v6_blend_area_footprint as footprint
import hls_v6_pan_sparse_transfer as v61
import hls_v6_prospective_geometry_execution as execution
import hls_v6_prospective_switch_inputs as endpoints
import hls_v6_sedoo_pan_cohort as cohort
import hls_v6_sedoo_pan_switch_eligibility as timeline
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import verify_source


DATA = R6 / "sedoo_pan_optical_panel"
BASE = RESULTS / "sedoo_pan_external"
PLAN = RESULTS / "PAN_AREA_SEDOO_PRODUCT_PLAN.json"
LOCK = BASE / "OPTICAL_EXECUTION_REGISTRATION.json"
INPUTS = BASE / "HLS_NATIVE_INPUTS.json"
MSI = BASE / "NATIVE_MSI_CATALOGUE.json"
REPAIR = BASE / "HLS_SOURCE_RECOVERY.json"
PAN = BASE / "VERIFIED_PAN_INPUTS.json"
ENDPOINTS = BASE / "SWITCH_L30_INPUTS.json"


def freeze():
    if PLAN.exists() or LOCK.exists() or INPUTS.exists():
        raise FileExistsError("Keep the scientific and acquisition registrations before receiver scoring")
    fixed = json.loads(cohort.PLAN.read_bytes())
    for name, digest in fixed["original_source_sha256"].items():
        verify_source(ROOT / name, digest)
    observed = json.loads(cohort.RECEIPT.read_bytes())
    verify_source(cohort.PLAN, observed["cohort_sha256"])
    verified = {(r["area"], r["day"]): r for r in observed["dates"] if r["actual_same_day_cross_source_visible_match"]}
    if (observed["target_red_or_nir_pixels_evaluated"] != 0
            or min(observed["visible_archive_matches"].values()) < fixed["min_dates_per_region"]):
        raise ValueError("The blind scene-source support did not reach the prespecified two-region minimum")
    sites = {a: [r for r in rows if (r["area"], r["day"]) in verified] for a, rows in fixed["regions"].items()}
    selected_sources = {r[m]["preserved_file"]: r[m]["sha256"] for image in verified.values()
                        for r in (image["published_source_tracking"]["original_member_receipts"],)
                        for m in ("pan", "pan_mask")}
    for name, digest in selected_sources.items():
        verify_source(ROOT/name, digest)
    old = json.loads(prior.FIXED_PLAN.read_bytes())
    previous = json.loads((RESULTS/"PAN_AREA_NATIVE_FRESH_PLAN.json").read_bytes())
    direct_visible_checks = ["whole_area_visible_30m_displacement", "whole_area_swir1_displacement",
                              "whole_area_equal_mean_swir1_visible_displacement"]
    methods = sorted((set(previous["strongest_same_information_controls"]) | set(old["strongest_same_information_controls"])
                      | set(direct_visible_checks) | {old["candidate"], v61.PROPOSED})-{footprint.AREA_MEASURED})
    source_files = {n: h for n,h in fixed["original_source_sha256"].items() if Path(n).name.startswith("stac_sedoo_pan_external_")}
    pinned_paths = (cohort.PLAN, cohort.RECEIPT, timeline.PLAN, timeline.OUT, Path(__file__), prior.FIXED_PLAN,
                    Path(execution.__file__), Path(execution.route.hls_transfer.__file__),
                    Path(execution.scoring.__file__), Path(footprint.__file__), Path(v61.__file__),
                    RESULTS / "PAN_AREA_SWIR_OFFSET_DEVELOPMENT.json")
    pinned = {p.relative_to(ROOT).as_posix(): checksum(p) for p in pinned_paths}
    select = {k: old[k] for k in ("baseline_official", "ndvi_gain_over_official", "ndvi_noninferiority_margin",
                                 "nir_date_win_fraction", "min_dates_per_region", "desired_dates_per_region",
                                 "donor_budget", "maximum_gap_days_for_temporal_application", "pan_photometric_input_trigger")}
    plan = select | {"scope": "independent SEDOO 15 m archive validation and equivalent 30 m geometry controls",
                     "candidate": footprint.AREA_MEASURED, "registered_v61_candidate": v61.PROPOSED,
                     "same_day_downstream_metric": "NIRv",
                     "same_input_controls": methods,
                     "sites": sites, "centers": fixed["locations"], "original_blind_cohort_sha256": checksum(cohort.PLAN),
                     "excluded_before_target_access": [r for r in observed["dates"] if not r["actual_same_day_cross_source_visible_match"]],
                     "source_metadata_sha256": source_files, "panchromatic_and_mask_sha256": selected_sources,
                     "script_and_protocol_sha256": pinned, "registered_utc": datetime.now(timezone.utc).isoformat(),
                     "temporal_exclusion_rule": "retain the original pairs, omit the corresponding application case whenever its fixed anchor was unavailable",
                     "target_product_scores_in_registration": 0}
    BASE.mkdir(exist_ok=True)
    write_json(PLAN, plan)
    write_json(LOCK, {"operation": plan["candidate"], "fixed_scene_plan_sha256": checksum(PLAN), "sites": sites,
                      "centers": plan["centers"], "source_metadata_sha256": source_files,
                      "script_and_protocol_sha256": pinned | {PLAN.relative_to(ROOT).as_posix(): checksum(PLAN)}})
    write_json(PAN, {"freeze_sha256": checksum(PLAN), "source": "SEDOO LS2S2WWMY Band 8 apparent reflectance",
                     "source_match_sha256": checksum(cohort.RECEIPT),
                     "dates": [{"area": a, "day": d,
                                "p_bands": {"path": v["pan"]["preserved_file"], "sha256": v["pan"]["sha256"]},
                                "p_mask": {"path": v["pan_mask"]["preserved_file"], "sha256": v["pan_mask"]["sha256"]},
                                "associated_hls_scene": p["hls_level1_tag"]}
                               for (a,d),p in verified.items() for v in (p["published_source_tracking"]["original_member_receipts"],)]})
    print("frozen input panel", {a: len(r) for a,r in sites.items()}, checksum(PLAN), flush=True)


@contextmanager
def settings():
    with ExitStack() as context:
        context.enter_context(patch.multiple(execution, EXT=DATA, LOCK=LOCK, MSI=MSI, HLS=INPUTS, REPAIR=REPAIR,
                                             OUT=BASE/"FULL_RESULTS.json", ALIGN=BASE/"PAN_ALIGNMENT.json"))
        context.enter_context(patch.multiple(execution.registration, OUT=PLAN, PROTOCOL=PLAN))
        context.enter_context(patch.multiple(endpoints, PLAN=timeline.PLAN, OUT=ENDPOINTS, DATA=DATA/"switch_l30"))
        context.enter_context(patch.object(endpoints.intervals, "OUT", timeline.OUT))
        yield


def collect():
    plan = json.loads(PLAN.read_bytes())
    for name, digest in (plan["script_and_protocol_sha256"] | plan["panchromatic_and_mask_sha256"]).items():
        verify_source(ROOT/name, digest)
    with settings():
        execution.main("collect-hls")
        endpoints.run(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "collect"))
    args = parser.parse_args()
    {"freeze": freeze, "collect": collect}[args.action]()
