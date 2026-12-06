"""Run the registered independent HLS panel through the existing readers and scorer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from requests import RequestException

import hls_v6_area_prospective_plan as registration
import hls_v6_blend_external as route
import hls_v6_prospective_geometry_scoring as scoring
import hls_v6_prospective_pan_intake as intake
import hls_v6_prospective_quality as quality
import hls_v6_prospective_switch_intervals as switch
from hls_v5_products import checksum
from hls_v6_atmosphere import find_original, path_for
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import R6, RESULTS, ROOT, timestamp_id, write_json
from scientific_replay import verify_source


EXT = R6 / "prospective_geometry_registered"
LOCK = RESULTS / "PAN_AREA_PROSPECTIVE_EXECUTION_REGISTRATION.json"
MSI = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_MSI_CATALOGUE.json"
HLS = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_HLS_INPUTS.json"
ALIGN = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_ALIGNMENTS.json"
REPAIR = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_SOURCE_RECOVERY.json"
OUT = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_RESULTS.json"


def candidates(plan):
    return [row for group in plan["sites"].values() for row in group]


def companion_inventory():
    fixed = json.loads(registration.OUT.read_bytes())
    directory = EXT / "sen2cor"
    directory.mkdir(parents=True, exist_ok=True)

    def lookup(row):
        identity = {field: row[field] for field in ("area", "day", "sentinel")}
        try:
            item = find_original(row, center=fixed["centers"][row["area"]], directory=directory)
        except RequestException as failure:
            return identity | {"status": type(failure).__name__}
        if item is None:
            return identity | {"status": "no_native_companion_found"}
        file = path_for(row, "stac.json", directory)
        return identity | {"status": "catalogue_match", "item": item["id"],
                           "catalogue": file.relative_to(ROOT).as_posix(), "sha256": checksum(file)}

    with ThreadPoolExecutor(max_workers=7) as pool:
        rows = list(pool.map(lookup, candidates(fixed)))
    counts = {a: sum(r["status"] == "catalogue_match" and r["area"] == a for r in rows) for a in fixed["sites"]}
    write_json(MSI, {"freeze_sha256": checksum(registration.OUT), "target_pixels_read": 0,
                     "exact_native_msi_catalogue_matches": counts, "dates": rows})
    print(counts, flush=True)


def freeze():
    if LOCK.exists() or HLS.exists() or ALIGN.exists() or OUT.exists():
        raise FileExistsError("The score implementation must be registered before this panel is collected")
    fixed = json.loads(registration.OUT.read_bytes())
    ancillary = json.loads(quality.OUT.read_bytes())
    interval = json.loads(switch.OUT.read_bytes())
    msi = json.loads(MSI.read_bytes())
    signature = checksum(registration.OUT)
    if interval["plan_sha256"] != signature or msi["freeze_sha256"] != signature:
        raise ValueError("The quality-only preflight does not cover the registered panel")
    source_list = {p: h for p, h in ancillary["source_metadata_sha256"].items()
                   if any(p.endswith(f"_{a}.json") for a in fixed["sites"])}
    source_ids = {item["id"] for p in source_list for item in json.loads((ROOT / p).read_bytes())["records"]}
    if any(r[k] not in source_ids for k in ("landsat", "sentinel") for r in candidates(fixed)):
        raise ValueError("A registered HLS scene is missing from the scientific source catalogue")
    packages = [registration.OUT, MSI, switch.OUT, route.REFERENCE, *(Path(mod.__file__) for mod in
                (scoring, intake, route, route.hls_transfer, switch)), Path(__file__)]
    hashes = fixed["script_and_protocol_sha256"] | {p.relative_to(ROOT).as_posix(): checksum(p) for p in packages}
    hashes |= {r["catalogue"]: r["sha256"] for r in msi["dates"] if r["status"] == "catalogue_match"}
    for name, digest in (hashes | source_list).items():
        verify_source(ROOT / name, digest)
    write_json(LOCK, {"operation": fixed["candidate"], "sites": fixed["sites"], "centers": fixed["centers"],
                      "fixed_scene_plan_sha256": signature, "source_metadata_sha256": source_list,
                      "script_and_protocol_sha256": hashes,
                      "scorer_registered_in_utc": datetime.now(timezone.utc).isoformat()})
    print({a: len(v) for a, v in fixed["sites"].items()}, checksum(LOCK), flush=True)


def paths():
    return patch.multiple(route, LOCK=LOCK, PROTOCOL=registration.PROTOCOL, HLS=HLS, PAN=intake.OUTPUT,
                          ALIGN=ALIGN, RECOVERY=REPAIR, OUT=OUT, EXT=EXT)


def official_pan(fixed):
    current = json.loads(intake.OUTPUT.read_bytes())
    if current["freeze_sha256"] != fixed["fixed_scene_plan_sha256"]:
        raise ValueError("The PAN receipt refers to a different set of precision-terrain-corrected scenes")
    wanted = {(r["area"], r["day"]): r["landsat_level1_scene"] for r in candidates(fixed)}
    found = {(r["area"], r["day"]): r["pan_record"]["LANDSAT_PRODUCT_ID"] for r in current["dates"]}
    if wanted != found or len(current["dates"]) != len(found):
        raise ValueError("The PAN inventory has an extra, omitted, or substituted date or Landsat product")
    accepted = [r for r in current["dates"] if r["status"] == "ok"]
    for row in accepted:
        band = row["p_bands"]
        verify_source(ROOT / band["path"], band["sha256"])
    return current, accepted


def verify_landsat_identity(case, exact_level1):
    stem = f"{case['area']}_{case['day']}"
    header_path = EXT / "spatial" / f"hls_tags_{stem}.json"
    grid_path = EXT / "spatial" / f"{stem}_landsat_stac.json"
    source = json.loads(header_path.read_bytes())
    original_grid = json.loads(grid_path.read_bytes())
    source_band = next(r for r in case["layers"] if (r["side"], r["band"]) == ("l", "B04"))
    tags = source["tags"]
    target = timestamp_id({"id": case["landsat"]})
    offset = [(v.strip(), abs((pd.Timestamp(t.strip()) - target).total_seconds()))
              for v, t in zip(tags["LANDSAT_PRODUCT_ID"].split(";"), tags["SENSING_TIME"].split(";"), strict=True)]
    winner, seconds = min(offset, key=lambda pair: pair[1])
    native = case["wrs"]
    props = original_grid["properties"]
    if (winner != exact_level1 or seconds >= 2 or source["source"] != source_band["source"]
            or native["landsat_hls"] != case["landsat"] or native["landsat_c2"] != original_grid["id"]
            or not route.original_landsat_match(exact_level1, native["landsat_c2"])
            or [native[f"native_wrs_{k}"] for k in ("transform", "shape", "epsg")]
            != [props[f"proj:{k}"] for k in ("transform", "shape", "epsg")]):
        raise ValueError(f"The exact Landsat production scene or its associated grid changed at {stem}")
    return {file.relative_to(ROOT).as_posix(): checksum(file) for file in (header_path, grid_path)}


def align():
    with paths():
        fixed = route.lock()
        receipt, accepted = official_pan(fixed)
        if not accepted:
            print("No registered 15 m PAN arrived; new labels were not scored.", flush=True)
            return
        # Adapt the intake's primary-plan signature to the execution manifest expected by the existing route.
        pan_path = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_PAN_ALIGNMENT_INPUTS.json"
        write_json(pan_path, receipt | {"freeze_sha256": checksum(LOCK), "official_intake_sha256": checksum(intake.OUTPUT)})
        with patch.object(route, "PAN", pan_path):
            route.align()


def score():
    with paths():
        fixed = route.lock()
        receipt, accepted = official_pan(fixed)
        if not accepted:
            print("No registered 15 m PAN arrived; new labels were not scored.", flush=True)
            return
        pan_path = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_PAN_ALIGNMENT_INPUTS.json"
        receipt_path = json.loads(pan_path.read_bytes())
        verify_source(intake.OUTPUT, receipt_path["official_intake_sha256"])
        with patch.object(route, "PAN", pan_path):
            _, cases, alignment = route.cases()
    if OUT.exists():
        raise FileExistsError("The initial registered scores are preserved")
    plan = json.loads(registration.OUT.read_bytes())
    spectra = pd.read_csv(route.REFERENCE)
    rows, inputs = [], {}
    for (area, day), case in cases.items():
        tag = f"{area}:{day}"
        identity = {"area": area, "site": area, "day": day}
        exact_pan = next(r for r in receipt["dates"] if (r["area"], r["day"]) == (area, day))
        if tag not in alignment["measured"]:
            rows.append(identity | {"overlap_folds": [], "exclusion": alignment["missing"].get(tag, case["status"])})
            continue
        if exact_pan["status"] != "ok":
            raise ValueError(f"Primary source substitution at {tag}")
        verified_grid = verify_landsat_identity(case, exact_pan["pan_record"]["LANDSAT_PRODUCT_ID"])
        pan, green = alignment["source_crops"][tag], alignment["green"][tag]
        sources = (*with_asset_receipts(case), *pan.values(), green)
        for r in sources:
            verify_source(ROOT / r["path"], r["sha256"])
        inputs[tag] = {r["path"]: r["sha256"] for r in sources} | verified_grid
        prepared = {"directions": alignment["measured"][tag], "pan": pan, "green": green}
        rows.append(scoring.evaluate(case, prepared, spectra, identity, plan))
        print(tag, len(rows[-1]["overlap_folds"]), flush=True)
    result = scoring.summarize(rows, plan)
    high = [r for r in rows if r.get("high_discrepancy")]
    high_sensitivity = scoring.summarize(high, plan, (scoring.common.RAW,))
    write_json(OUT, {"scope": "registered new independent same-day panel", "freeze_sha256": checksum(LOCK),
                     "input_hashes": inputs, "dates": rows,
                     "registered_high_photometric_discrepancy": high_sensitivity} | result)
    print(result["checks"], flush=True)


def main(action):
    if action == "catalogue":
        companion_inventory()
    elif action == "freeze":
        freeze()
    elif action == "collect-hls":
        with paths(), route.settings():
            try:
                route.hls_transfer.collect_hls()
            except RequestException as failure:
                if not HLS.exists():
                    raise
                manifest = json.loads(HLS.read_bytes())
                if (manifest["freeze_sha256"] != checksum(LOCK)
                        or len(manifest["dates"]) != manifest["n_frozen_requests"]):
                    raise
                route.hls_transfer.normalize(HLS, EXT / "normalized_headers", keep_original=True)
                write_json(REPAIR, {"freeze_sha256": checksum(LOCK), "status": "optional_usgs_recovery_unreachable",
                                    "error_type": type(failure).__name__})
    elif action == "align":
        align()
    elif action == "score":
        score()
    else:
        with paths():
            fixed = route.lock()
        _, accepted = official_pan(fixed)
        print({"registered_sites": {a: len(v) for a, v in fixed["sites"].items()}, "verified_pan_scenes": len(accepted),
               "hls_receipt_exists": HLS.exists(), "new_score_exists": OUT.exists()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("catalogue", "freeze", "collect-hls", "align", "score", "audit"))
    main(cli.parse_args().action)
