"""Independently evaluate the feasible native 30 m geometry arm and its actual NIRv use."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import hls_v6_native_visible_displacement as visible
import hls_v6_prospective_geometry_execution as execution
import hls_v6_prospective_geometry_scoring as spatial
import hls_v6_prospective_hls_receipt_audit as audit
import hls_v6_prospective_native_visible_inputs as acquisition
import hls_v6_prospective_switch_inputs as endpoints
import hls_v6_prospective_switch_intervals as registration
import hls_v6_prospective_switch_reference as reference
import hls_v6_prospective_switch_scoring as temporal
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


LOCK = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_VISIBLE_PRODUCT_REGISTRATION.json"
OUT = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_VISIBLE_PRODUCT_RESULTS.json"
PHOTOMETRIC = set(spatial.sparse.CANDIDATES) | set(spatial.common.CANDIDATES)


def freeze():
    if any(p.exists() for p in (LOCK, OUT, execution.OUT, temporal.OUT)):
        raise FileExistsError("This comparative arm must be fully registered before NIR scores are opened")
    primary = json.loads(spatial.PLAN.read_bytes())
    controls = [r for r in primary["strongest_same_information_controls"] if r not in PHOTOMETRIC]
    skipped = sorted(set(primary["strongest_same_information_controls"])-set(controls))
    sources = (Path(__file__), visible.LOCK, visible.OUT, Path(visible.__file__), spatial.PLAN, execution.LOCK,
               temporal.LOCK, audit.OUT, acquisition.OUT, acquisition.LANDSAT, endpoints.OUT, registration.OUT,
               registration.ANCHORS, execution.HLS, spatial.route.REFERENCE)
    write_json(LOCK, {"scope": "new two-region comparison with native 30 m red/green providing the displacement",
                      "locked_in_utc": datetime.now(timezone.utc).isoformat(),
                      "geometry_day_exclusion_rule": "failed visible-only calibration before the SWIR evaluation, or insufficient fixed label support",
                      "candidate_local_model": primary["candidate"], "native_input_primary_controls": controls,
                      "requires_independent_full_pan_panel": skipped,
                      "files_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in sources}})
    print(len(controls), checksum(LOCK), flush=True)


def native_score(case, alignment, spectra, identity, plan):
    directions = alignment["directions"]
    row = spatial.area.evaluate(case, directions, spectra, identity)
    if row["overlap_folds"]:
        candidate = spatial.swir.evaluate(case, row, directions)
        spatial.merge_scores(row, candidate)
        for f in row["overlap_folds"]:
            scores = f["limited_donor_scores"]["32"]
            # The two registered area-average names are the same arithmetic mean on these pixels.
            scores[spatial.sparse.AVERAGE] = scores[spatial.swir.NEUTRAL]
    return row | {"high_discrepancy": False}


def score():
    if OUT.exists():
        raise FileExistsError("Preserve the initial independent product verdict")
    locked = json.loads(LOCK.read_bytes())
    for file, digest in locked["files_sha256"].items():
        verify_source(ROOT/file, digest)
    plan = json.loads(spatial.PLAN.read_bytes())
    plan["strongest_same_information_controls"] = locked["native_input_primary_controls"]
    geometry = json.loads(visible.OUT.read_bytes())["dates"]
    cases, footprint, independent = ({(r["area"], r["day"]): r for r in source} for source in
                                      (json.loads(execution.HLS.read_bytes())["dates"],
                                       json.loads(registration.ANCHORS.read_bytes())["records"],
                                       json.loads(endpoints.OUT.read_bytes())["dates"]))
    received = json.loads(audit.OUT.read_bytes())["retained_input_hashes"]
    spectra = pd.read_csv(spatial.route.REFERENCE)
    rows, exclusions, fields = [], [], {}
    for item in geometry:
        key = item["area"], item["day"]
        identity = {"area": key[0], "site": key[0], "day": key[1]}
        shifts = item["fitted_visible_offsets"]
        if shifts is None:
            exclusions.append(identity | {"reason": "insufficient_visible_calibration"})
            continue
        for filename, digest in received[":".join(key)].items():
            verify_source(ROOT/filename, digest)

        def retain(case, alignment, spectra, identity, plan):
            value = native_score(case, alignment, spectra, identity, plan)
            rows.append(value)
            return value

        with patch.object(spatial, "evaluate", retain), patch.object(temporal, "PRIOR_GATED", {}):
            predicted = temporal.scene(cases[key], {"directions": shifts}, spectra, identity, plan,
                                       registration.anchor_support(footprint[key]))
        if predicted is not None:
            fields[key] = predicted
        else:
            exclusions.append(identity | {"reason": "insufficient_32_donor_receivers"})
        print(*key, len(rows[-1]["overlap_folds"]), flush=True)
    regions = json.loads(registration.OUT.read_bytes())["site_summary"]
    intervals, absent = [], []
    with patch.object(temporal, "PRIOR_GATED", {}):
        for area, site in regions.items():
            for pair in site["selected_nonoverlapping_intervals"]:
                anchor, other = (area, pair["switch_day"]), (area, pair["l30_only_day"])
                entry = {"area": area, "dates": sorted([anchor[1], other[1]]), "sentinel_day": anchor[1]}
                landsat = independent[other]
                if anchor not in fields or any(v["status"] != "ok" for v in landsat["layers"]):
                    absent.append(entry | {"reason": "independent_endpoint_unavailable"})
                    continue
                l30 = reference.observation(landsat["layers"], registration.l30_support({"layers": landsat["quality_layers"]}))
                s30 = fields[anchor]
                earlier = anchor[1] < other[1]
                first, last = (s30, l30) if earlier else (l30, s30)
                outcome = temporal.change(first, last, plan, sentinel_first=earlier, sentinel_last=not earlier)
                if outcome is not None:
                    intervals.append(entry | outcome)
                else:
                    absent.append(entry | {"reason": "no_common_90m_support"})
        changes = temporal.summary(intervals, plan)
    same_day = spatial.summarize(rows, plan)
    write_json(OUT, {"registration_sha256": checksum(LOCK), "scope": locked["scope"],
                     "stable_same_day_results": same_day, "actual_nirv_switch_results": changes,
                     "dates": rows, "exclusions": exclusions, "intervals": intervals, "excluded_intervals": absent})
    print(same_day["checks"], len(intervals), changes.get("stable_mae_improvement"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "score"))
    {"freeze": freeze, "score": score}[cli.parse_args().action]()
