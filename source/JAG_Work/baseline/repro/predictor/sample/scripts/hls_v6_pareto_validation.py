"""Freeze, retrieve, score and replay the V6.1 independent HLS Pareto study."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BufferedReader
from itertools import combinations
import json
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
from pyproj import Geod

import hls_v6_joint_band_diagnostic as ratio
import hls_v6_pan_geographic_validation as original
import hls_v6_pan_simple_validation as fourth
import hls_v6_pareto_sources as sources
import hls_v6_pareto_statistics as statistics
from hls_v5_products import checksum
from hls_v6_geographic_replay import counts_from_map, with_asset_receipts
from hls_v6_inputs import CANDIDATES, R6, RESULTS, ROOT, write_json
from hls_v6_pan_panel_screen import regional_selection
from hls_v6_pan_registration_probe import BoundedZipRanges, index_rows
from hls_v6_pan_sparse_transfer import PROPOSED
from hls_v6_pareto_case import evaluate, verify_nirv_map
from scientific_replay import compare_scientific_result, verify_source


EXT = R6 / "pareto_geographic_validation"
LOCK = RESULTS / "PARETO_INDEPENDENT_FREEZE.json"
PROTOCOL = RESULTS / "PARETO_INDEPENDENT_PROTOCOL.md"
HLS = RESULTS / "PARETO_HLS_INPUTS.json"
PAN = RESULTS / "PARETO_PAN_INPUTS.json"
ALIGNMENT = RESULTS / "PARETO_ORIGINAL_ALIGNMENTS.json"
REPAIR = RESULTS / "PARETO_HLS_SOURCE_RECOVERY.json"
OUT = RESULTS / "PARETO_INDEPENDENT_RESULTS.json"
REPLAY = RESULTS / "PARETO_INDEPENDENT_REPLAY.json"
MAPS = RESULTS / "pareto_geographic_product_maps"
PREFERRED = ("danube_alpine_foreland", "western_iberia", "western_balkans", "western_france", "scandinavia_additional",
             "northern_italian_lowlands", "west_african_lowlands", "amazon_foothills")
GEODESIC = Geod(ellps="WGS84")


def distance(a, b):
    return GEODESIC.inv(*a, *b)[2]/1000.


def prior_centers():
    found = {a: spec[0] for a, spec in CANDIDATES.items()}
    for name in (original.REGISTRATION, fourth.REGISTRATION, RESULTS/"NATIVE_EXTERNAL_TRANSFER2_FREEZE.json"):
        if name.is_file():
            found.update(json.loads(name.read_bytes()).get("centers", {}))
    from pyproj import Transformer
    dev_window = R6/"pan_sample_ls2s2/31TCJ_12_31TCJ_12.json"
    original_meta = json.loads(dev_window.read_bytes())
    xmin, ymin, xmax, ymax = original_meta["aoi"]
    found["pan_dev_31tcj12"] = Transformer.from_crs(original_meta["crs"], 4326, always_xy=True).transform((xmin+xmax)/2, (ymin+ymax)/2)
    return found


def select_panel(metadata):
    prior = prior_centers()
    centers = metadata["coordinates"]
    distances = {key: min(distance(where, x) for x in prior.values()) for key, where in centers.items()}
    possible = {g: regional_selection([r for r in metadata["all_geometry_checks"][g] if distances[r["area"]]>=150])
                for g in PREFERRED}
    enough = [g for g, dates in possible.items() if len(dates)>=10]
    ranked = []
    for a, b in combinations(enough, 2):
        nearest = min(distance(centers[x["area"]], centers[y["area"]]) for x in possible[a] for y in possible[b])
        if nearest>=500:
            ranked.append((a, b, nearest))
    print("qualified independent candidates", {k: len(v) for k, v in possible.items()}, flush=True)
    if not ranked:
        raise ValueError("Fewer than two new well-supported regions meet the fixed geographic screen")
    a, b, closest = ranked[0]
    rows = {g: possible[g] for g in (a, b)}
    return rows, closest, distances


def freeze():
    if LOCK.is_file() or any(p.is_file() for p in EXT.rglob("*")):
        raise FileExistsError("New optical windows must remain unopened during prospective registration")
    metadata = json.loads(sources.SCREEN.read_bytes())
    selected, closest, distances = select_panel(metadata)
    candidates = json.loads(sources.ARCHIVE.read_bytes())["groups"]
    published = {r["area"].lower(): r for windows in candidates.values() for r in windows}
    cases = defaultdict(list)
    areas = {}
    for group, rows in selected.items():
        for r in rows:
            cases[r["area"]].append(r)
            areas[r["area"]] = group
    paths = json.loads(original.REGISTRATION.read_bytes())["script_and_protocol_sha256"]
    code = [ROOT/"scripts"/name for name in ("hls_v6_pareto_case.py", "hls_v6_pareto_validation.py", "hls_v6_pareto_statistics.py",
                                            "hls_v6_pareto_sources.py", "hls_v6_pareto_history.py", "hls_v6_joint_band_diagnostic.py",
                                            "hls_v6_pan_simple_validation.py")]
    local = [*code, ROOT/"GOAL_V6_1.md", PROTOCOL, sources.SCREEN, sources.ARCHIVE, fourth.OUT, ratio.OUT]
    frozen_hashes = paths | {p.relative_to(ROOT).as_posix(): checksum(p) for p in local}
    raw_v6 = json.loads(original.OUT.read_bytes())
    controls = [k for k in raw_v6["paired_summary"]["mean_date_scores"] if k not in {"official", "published_red", PROPOSED}]
    controls.extend(ratio.VARIANTS)
    source_meta = {path: sha for path, sha in metadata["source_metadata_sha256"].items() if any(path.endswith(f"_{a}.json") for a in cases)}
    options = {"state": "prospective_before_any_new_reflectance_reads", "time_utc": datetime.now(timezone.utc).isoformat(),
               "operation": PROPOSED, "min_dates_per_region": 5, "desired_dates_per_region": 8, "donor_budget": 32,
               "ndvi_gain_over_official": .004, "noninferiority_margin": statistics.NDVI_MARGIN, "nir_win_fraction": .8,
               "sites": dict(cases), "group_by_site": areas, "centers": {a: metadata["coordinates"][a] for a in cases},
               "nearest_other_verification_region_km": closest, "nearest_prior_window_km_at_site": {a: distances[a] for a in cases},
               "archive_split": {a: published[a]["archive_split"] for a in cases},
               "same_information_controls": controls, "script_and_protocol_sha256": frozen_hashes, "source_metadata_sha256": source_meta}
    write_json(LOCK, options)
    print("prospectively locked", {name: len(rows) for name, rows in selected.items()}, "gap", closest, checksum(LOCK), flush=True)


def locked(catalogue=False):
    raw = json.loads(LOCK.read_bytes())
    for name in ("script_and_protocol_sha256", "source_metadata_sha256") if catalogue else ("script_and_protocol_sha256",):
        for local, sha in raw[name].items():
            verify_source(ROOT / local, sha)
    return raw


@contextmanager
def settings():
    with patch.multiple(original, EXT=EXT, REGISTRATION=LOCK, PROTOCOL=PROTOCOL, HLS_INPUTS=HLS,
                        SOURCE_REPAIR=REPAIR, PAN_INPUTS=PAN, OBSERVATIONS=ALIGNMENT, OUT=OUT, MAPS=MAPS):
        yield


def fetch_pan(area, cases, split):
    source, size = (sources.TRAIN, sources.TRAIN_SIZE) if split == "train" else (original.SOURCE, original.SIZE)
    data = {}
    with BoundedZipRanges(source, "*", size) as remote, ZipFile(BufferedReader(remote)) as archive:
        meta = archive.getinfo(f"{split}_{area.upper()}.zip")
        with original.open_child(remote, meta) as child:
            base = next(n for n in child.namelist() if n.endswith("/landsat/index_pan.csv"))
            directory = base.rsplit("/", 1)[0]
            members = index_rows(child.read(base))
            for scenario in cases:
                day = scenario["day"]
                data[day] = {}
                for role in ("bands", "mask"):
                    member = f"{directory}/{members[day][role]}"
                    path = EXT/"pan"/f"{area}_{member.rsplit('/', 1)[1]}"
                    if not path.is_file():
                        temporary = path.with_suffix(".part")
                        temporary.write_bytes(child.read(member))
                        temporary.replace(path)
                    data[day]["p_"+role] = {"path": path.relative_to(ROOT).as_posix(), "sha256": checksum(path),
                                            "source_child_zip": meta.filename, "source_member": member}
        return area, {"source": source, "archive_size": size, "days": data, "byte_support_hashes": remote.receipts}


def collect_pan():
    options = locked(catalogue=True)
    (EXT/"pan").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(fetch_pan, site, rows, options["archive_split"][site]) for site, rows in options["sites"].items()]
        results = dict(f.result() for f in tasks)
    write_json(PAN, {"freeze_sha256": checksum(LOCK), "raw_panchromatic_sources": results})
    print("archived PAN acquisitions", {a: len(r["days"]) for a, r in results.items()}, flush=True)


def study_data():
    lock = locked()
    hls, alignment, pan = (json.loads(p.read_bytes()) for p in (HLS, ALIGNMENT, PAN))
    if not all(x["freeze_sha256"] == checksum(LOCK) for x in (hls, alignment, pan)):
        raise ValueError("Original data registrations disagree")
    slots = {(a, r["day"]): (r["landsat"], r["sentinel"]) for a, rows in lock["sites"].items() for r in rows}
    rows = {(r["area"], r["day"]): r for r in hls["dates"]}
    if slots.keys() != rows.keys() or any(slots[k] != (r["landsat"], r["sentinel"]) for k, r in rows.items()):
        raise ValueError("Optical dates and sensors must match the fixed registration")
    return lock, rows, alignment, pan["raw_panchromatic_sources"]


def score():
    lock, rows, alignment, _ = study_data()
    spectral = pd.read_csv(original.REFERENCE)
    records = []
    for (site, day), case in rows.items():
        group = lock["group_by_site"][site]
        offset = alignment["diagnostics"].get(f"{site}:{day}")
        result = {"area": group, "site": site, "day": day, "acquisition": case["status"], "overlap_folds": [],
                  "landsat_platform": case["landsat_platform"], "sentinel_platform": case["sentinel_platform"]}
        if case["status"] == "ok" and offset:
            result.update(evaluate(case, offset, spectral, MAPS))
        records.append(result)
        print(group, site, day, len(result["overlap_folds"]), flush=True)
    grade = statistics.decide(records, lock)
    state = "passed_independent_multimetric_checks" if all(grade["checks"].values()) else "independent_multimetric_checks_incomplete"
    write_json(OUT, {"state": state, "freeze_sha256": checksum(LOCK), "operation": PROPOSED,
                     "all_frozen_dates": records} | grade)
    print({a:r["n_dates"] for a,r in grade["regions"].items()}, grade["checks"], flush=True)


def replay(review=False):
    lock, rows, alignment, pan = study_data()
    points = json.loads(OUT.read_bytes())
    verify_source(LOCK, points["freeze_sha256"])
    refr = pd.read_csv(original.REFERENCE)
    checked_sources, checked_pixels, remeasured = 0, 0, 0
    rebuilt = []
    for record in points["all_frozen_dates"]:
        site, day = record["site"], record["day"]
        r = rows[site, day]
        if record["overlap_folds"] and (not review or (ROOT/record["application_product"]["path"]).is_file()):
            shipped = record["application_product"]
            verify_source(ROOT/shipped["path"], shipped["sha256"])
            proof = record["conserved_support"]["native_conserved_product"]
            verify_source(ROOT/proof["path"], proof["sha256"])
            mapped = counts_from_map(ROOT/shipped["path"], record, PROPOSED)
            if verify_nirv_map(record) != mapped:
                raise AssertionError("The NIRv and NDVI products disagree about the validation support")
            checked_pixels += mapped
        if r["status"] != "ok" or f"{site}:{day}" not in alignment["diagnostics"]:
            rebuilt.append(record)
            continue
        d = f"{site}:{day}"
        green = alignment["green_sources"][d]
        photos = pan[site]["days"][day]
        originals = [*with_asset_receipts(r), *photos.values(), green]
        if review and not all((ROOT/a["path"]).is_file() for a in originals):
            rebuilt.append(record)
            continue
        for a in originals:
            verify_source(ROOT/a["path"], a["sha256"])
            checked_sources+=1
        shifts = original.original_displacement(r, green, photos)
        equivalent(alignment["diagnostics"][d], shifts)
        independently = evaluate(r, shifts, refr)
        comparable = {k: record[k] for k in independently}
        if "conserved_support" in comparable:
            comparable["conserved_support"] = {k: v for k, v in comparable["conserved_support"].items() if k != "native_conserved_product"}
        equivalent(comparable, independently)
        rebuilt.append(record | independently)
        remeasured += 1
    rebuilt_grade = statistics.decide(rebuilt, lock)
    equivalent({k: points[k] for k in rebuilt_grade}, rebuilt_grade)
    write_json(REPLAY, {"scope": "clean archive" if review else "full workspace",
                       "freeze_sha256": points["freeze_sha256"], "independently_remeasured_dates": remeasured,
                       "strict_native_hashes": checked_sources, "heldout_product_pixel_dates": checked_pixels,
                       "verified_checks": rebuilt_grade["checks"]})
    print(remeasured, checked_sources, checked_pixels, rebuilt_grade["checks"], flush=True)


def equivalent(a, b):
    compare_scientific_result(".json", json.dumps(a, sort_keys=True).encode(), json.dumps(b, sort_keys=True).encode())


if __name__ == "__main__":
    commands = {"freeze": freeze, "collect-pan": collect_pan, "collect-hls": original.collect_hls,
                "align": original.align, "score": score, "replay": replay, "review": lambda: replay(True)}
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=commands)
    action = cli.parse_args().action
    if action in ("collect-hls", "align"):
        with settings():
            commands[action]()
    else:
        commands[action]()
