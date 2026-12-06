"""Freeze and execute a new independent trial of the existing whole-area HLS method."""

import argparse
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

import hls_v6_area_native_fresh_screen as qualification
import hls_v6_area_native_mechanism_replay as development
import hls_v6_native_visible_product_validation as shared
import hls_v6_prospective_geometry_execution as optical
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import verify_source


PLAN = RESULTS / "PAN_AREA_NATIVE_FRESH_PLAN.json"
CSV = RESULTS / "PAN_AREA_NATIVE_FRESH_PAN_REQUEST.csv"
PROTOCOL = RESULTS / "PAN_AREA_NATIVE_FRESH_PROTOCOL.md"
BASE = RESULTS / "native_area_fresh"
EXT = R6 / "native_area_fresh"
FACTOR_CONTROLS = {k: f"area_factorial_process_{k}" for k in range(1, 7)}
prior_native_score = shared.native_score


def freeze():
    if PLAN.exists() or (BASE / "NATIVE_PRODUCT_RESULTS.json").exists():
        raise FileExistsError("Preserve the initial regional nomination and treatment")
    census = json.loads(qualification.OUT.read_bytes())
    if census["pan_pixels_opened"] or census["target_reflectance_pixels_opened"]:
        raise ValueError("The eligibility gate must precede access to receiver scores")
    old = json.loads(shared.spatial.PLAN.read_bytes())
    candidates = census["centers"]
    def distance(a, b):
        return optical.route.GEODESIC.inv(*candidates[a], *candidates[b])[2]/1000

    counts = {a: r["dates_passing_necessary_masks_and_angles"] for a,r in census["summary"].items()}
    qualified = [a for a, n in counts.items() if n >= old["desired_dates_per_region"]]
    pairs = [p for p in combinations(sorted(qualified), 2) if distance(*p) >= 500.]
    sites = min(pairs, key=lambda p: (-min(counts[a] for a in p), -sum(counts[a] for a in p), p))
    centers = {a: candidates[a] for a in sites}
    original = optical.registration
    selected = {a: [original.planned_scene(r, centers[a]) for r in census["records"]
                    if r["area"]==a and r["ancillary_qualification"].get("possible_held_quadrants", 0)>0] for a in sites}
    receipt = {layer["path"]: layer["sha256"] for r in census["records"] if r["area"] in sites
               for layer in r["layers"] if layer["status"]=="ok"}
    source = {p: value for p,value in census["source_metadata_sha256"].items() if any(p.endswith(f"_{a}.json") for a in sites)}
    pieces = (Path(__file__), PROTOCOL, qualification.OUT, Path(qualification.__file__), development.OUT,
              shared.OUT, shared.LOCK, Path(shared.__file__), Path(shared.visible.__file__), Path(shared.temporal.__file__),
              Path(shared.registration.__file__), Path(shared.endpoints.__file__), Path(shared.acquisition.__file__),
              Path(shared.reference.__file__), Path(shared.spatial.__file__), Path(shared.spatial.swir.__file__),
              Path(optical.__file__), Path(shared.audit.__file__), Path(development.factorial.__file__),
              Path(development.paired.__file__))
    package = old["script_and_protocol_sha256"] | {p.relative_to(ROOT).as_posix(): checksum(p) for p in pieces}
    for name, digest in (package | receipt | source).items():
        verify_source(ROOT/name, digest)
    delimited = StringIO(newline="")
    values = [original.csv_fields(r) for group in selected.values() for r in group]
    writer = csv.DictWriter(delimited, fieldnames=values[0])
    writer.writeheader()
    writer.writerows(values)
    request = delimited.getvalue().encode("utf-8-sig")
    CSV.write_bytes(request)
    controls = sorted((set(old["strongest_same_information_controls"]) | {old["candidate"], *FACTOR_CONTROLS.values()})-{development.WHOLE})
    criteria = ("min_dates_per_region", "desired_dates_per_region", "donor_budget", "ndvi_gain_over_official",
                "ndvi_noninferiority_margin", "nir_date_win_fraction", "baseline_official", "same_day_downstream_metric",
                "maximum_gap_days_for_temporal_application", "pan_photometric_input_trigger")
    policy = {k: old[k] for k in criteria}
    write_json(PLAN, policy | {"state": "fresh two-region areas qualified using only ancillary and source metadata",
                                "candidate": development.WHOLE, "operation": development.WHOLE,
                                "scene_request_csv_sha256": sha256(request).hexdigest(), "centers": centers, "sites": selected,
                                "nearest_prior_regions_km": {a:census["nearest_to_any_old_frozen_site_km"][a] for a in sites},
                                "distance_km_between_regions": distance(*sites), "locked_in_utc": datetime.now(timezone.utc).isoformat(),
                                "strongest_same_information_controls": controls, "source_metadata_sha256": source,
                                "fmask_and_angles_original_crops_sha256": receipt, "script_and_protocol_sha256": package})
    print({a: len(rows) for a,rows in selected.items()}, checksum(PLAN), flush=True)


def expanded_scores(case, alignment, spectra, identity, plan):
    replay = development.factorial.replay_products
    controls = {}

    def states(*args):
        for fold, mask, values, truth, grid in replay(*args):
            controls[fold["quadrant"]] = {name: shared.spatial.swir.metrics(values[k], truth) for k,name in FACTOR_CONTROLS.items()}
            yield fold, mask, values, truth, grid

    with patch.object(development.factorial, "replay_products", states):
        row = prior_native_score(case, alignment, spectra, identity, plan)
    for fold in row["overlap_folds"]:
        fold["limited_donor_scores"]["32"].update(controls[fold["quadrant"]])
    return row


@contextmanager
def paths():
    BASE.mkdir(parents=True, exist_ok=True)
    setup = {
        optical.registration: {"OUT": PLAN, "PROTOCOL": PROTOCOL},
        optical: {"EXT": EXT, "LOCK": PLAN, "HLS": BASE/"HLS_NATIVE_INPUTS.json", "REPAIR": BASE/"HLS_SOURCE_RECOVERY.json",
                  "OUT": BASE/"FULL_PAN_RESULTS.json", "ALIGN": BASE/"FULL_PAN_ALIGNMENTS.json"},
        shared.spatial: {"PLAN": PLAN},
        shared.registration: {"PLAN": PLAN, "ANCHORS": qualification.OUT, "OUT": BASE/"SWITCH_INTERVALS.json", "DATA": EXT/"switch_quality"},
        shared.endpoints: {"PLAN": PLAN, "OUT": BASE/"SWITCH_L30_INPUTS.json", "DATA": EXT/"switch_l30"},
        shared.audit: {"OUT": BASE/"HLS_INPUT_AUDIT.json"},
        shared.acquisition: {"OUT": BASE/"VISIBLE_INPUTS.json", "LANDSAT": BASE/"LANDSAT_VISIBLE_INPUTS.json", "EXT": EXT/"oli_visible"},
        shared.visible: {"LOCK": BASE/"VISIBLE_GEOMETRY_REGISTRATION.json", "OUT": BASE/"VISIBLE_GEOMETRY_RESULTS.json"},
        shared.reference: {"OUT": BASE/"SWITCH_L30_REFERENCE.json"},
        shared.temporal: {"LOCK": BASE/"FULL_PAN_SWITCH_REGISTRATION.json", "OUT": BASE/"FULL_PAN_SWITCH_RESULTS.json"},
        shared: {"LOCK": BASE/"NATIVE_PRODUCT_REGISTRATION.json", "OUT": BASE/"NATIVE_PRODUCT_RESULTS.json", "native_score": expanded_scores},
    }
    with ExitStack() as context:
        for module, values in setup.items():
            context.enter_context(patch.multiple(module, **values))
        yield


def collect_optical():
    with patch.object(optical.route.hls_transfer.native, "crop", qualification.masked_grid_crop):
        optical.main("collect-hls")
    shared.audit.run()
    shared.acquisition.run()


def collect_pairs():
    with patch.object(shared.registration, "crop", qualification.masked_grid_crop):
        shared.registration.run("register")
    shared.endpoints.run(False)


def score():
    shared.visible.freeze()
    shared.visible.prospective_geometry()
    shared.reference.run(False)
    shared.temporal.freeze()
    shared.freeze()
    shared.score()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "collect-optical", "collect-pairs", "score"))
    action = cli.parse_args().action
    if action == "freeze":
        freeze()
    else:
        with paths():
            {"collect-optical": collect_optical, "collect-pairs": collect_pairs, "score": score}[action]()
