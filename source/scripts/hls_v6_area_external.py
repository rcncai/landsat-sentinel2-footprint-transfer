"""Freeze and independently evaluate the area-integrated HLS footprint correction."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pyproj import Transformer

import hls_v6_area_california_panel as california
import hls_v6_area_future_panel as nomination
import hls_v6_area_product as product
import hls_v6_blend_area_footprint as footprint
import hls_v6_blend_external as route
import hls_v6_blend_provenance as provenance
import hls_v6_pareto_statistics as rules
from hls_v5_products import checksum
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import compare_scientific_result, verify_source


BLEND_LOCK = route.LOCK
OLD_NO_WARP = route.NO_NATIVE_PAN
CANDIDATE = footprint.AREA_NO_WARP
MATCHED = footprint.AREA_NO_DETAIL
LOCK = RESULTS/"PAN_AREA_EXTERNAL_FREEZE.json"
PROTOCOL = RESULTS/"PAN_AREA_EXTERNAL_PROTOCOL.md"
HLS = RESULTS/"PAN_AREA_EXTERNAL_HLS_INPUTS.json"
PAN = RESULTS/"PAN_AREA_EXTERNAL_PAN_INPUTS.json"
ALIGN = RESULTS/"PAN_AREA_EXTERNAL_ALIGNMENTS.json"
REPAIR = RESULTS/"PAN_AREA_EXTERNAL_SOURCE_RECOVERY.json"
OUT = RESULTS/"PAN_AREA_EXTERNAL_RESULTS.json"
REPLAY = RESULTS/"PAN_AREA_EXTERNAL_REPLAY.json"
PROVENANCE = RESULTS/"PAN_AREA_EXTERNAL_PROVENANCE_AUDIT.json"
EXT = R6/"pan_area_external"
MAPS = RESULTS/"pan_area_external_products"
REFERENCE = route.REFERENCE


@contextmanager
def alternate_paths():
    with patch.multiple(route, LOCK=LOCK, PROTOCOL=PROTOCOL, HLS=HLS, PAN=PAN, ALIGN=ALIGN,
                        RECOVERY=REPAIR, OUT=OUT, REPLAY=REPLAY, EXT=EXT, MAPS=MAPS):
        yield


def freeze():
    if LOCK.exists() or any((EXT/b).exists() for b in ("pan", "hls", "sen2cor")):
        raise FileExistsError("A prospective panel cannot reuse an existing registration or exposed pixel window")
    previous = json.loads(BLEND_LOCK.read_bytes())
    discovered = json.loads(nomination.SCREEN.read_bytes())
    west = json.loads(california.SCREEN.read_bytes())
    raw_catalogues = [json.loads(p.read_bytes()) for p in (nomination.PAN, california.PAN)]
    counts = {a: n for c in raw_catalogues for a, n in c["counts"].items()}
    north_america = max((california.REGION, "manitoba_red_river"), key=lambda a: (counts[a], a))
    chosen = ("hokkaido_tokachi", north_america)
    all_centers = discovered["centers"] | west["centers"]
    centroids = {a: all_centers[a] for a in chosen}
    rows = {(r["area"], r["day"]): r for screen in (discovered, west)
            for values in screen["qualified_without_pan_pixels"].values() for r in values}
    sites = {a: [] for a in chosen}
    for catalog in raw_catalogues:
        for row in catalog["dates"]:
            area, day = row["area"], row["day"]
            if area not in sites or not row["pan_record"]["LANDSAT_PRODUCT_ID"].endswith("_T1"):
                continue
            candidate = rows[area, day]
            epsg = 32600+int(candidate["landsat"].split(".")[2][1:3])
            x,y = Transformer.from_crs(4326, epsg, always_xy=True).transform(*centroids[area])
            px, py = round(x/15)*15, round(y/15)*15
            sites[area].append(candidate | {"pan_record": row["pan_record"], "pan_epsg": epsg,
                                            "pan_bbox": [px-4950, py-4950, px+4950, py+4950]})
    if min(map(len,sites.values())) < 10:
        raise ValueError("A geography lacks the prespecified registration support")
    legacy = route.prior_centers() | previous["centers"]
    previous_pareto = RESULTS/"PARETO_INDEPENDENT_FREEZE.json"
    legacy.update(json.loads(previous_pareto.read_bytes())["centers"])
    distance = {a: min(route.GEODESIC.inv(*xy, *old)[2]/1000 for old in legacy.values())
                for a,xy in centroids.items()}
    interregional = route.GEODESIC.inv(*centroids[chosen[0]], *centroids[chosen[1]])[2]/1000
    if min(distance.values()) < 150 or interregional < 500:
        raise ValueError("The previously exposed work remains spatially too close")
    assets = (Path(__file__), BLEND_LOCK, PROTOCOL, footprint.EVIDENCE, footprint.OUT, REFERENCE,
              nomination.SCREEN, nomination.IDENTITIES, nomination.PAN,
              california.SCREEN, california.IDENTITIES, california.PAN,
              ROOT/"scripts/hls_v6_area_future_panel.py", ROOT/"scripts/hls_v6_area_california_panel.py",
              ROOT/"scripts/hls_v6_area_product.py", ROOT/"scripts/hls_v6_blend_area_footprint.py",
              ROOT/"scripts/hls_v6_blend_provenance.py")
    signed = previous["script_and_protocol_sha256"] | {p.relative_to(ROOT).as_posix(): checksum(p) for p in assets}
    previous_controls = set(previous["same_information_controls"]) | {previous["operation"]}
    new_controls = {MATCHED, footprint.AREA_MEASURED, footprint.AREA_NO_PAN, footprint.AREA_NO_NATIVE}
    lock = {k: previous[k] for k in ("ndvi_gain_over_official", "ndvi_noninferiority_margin", "nir_date_win_fraction",
                                    "desired_dates_per_region", "min_dates_per_region", "donor_budget", "pan_source", "pan_interpolation")}
    lock.update({"operation":CANDIDATE, "sites":sites, "centers":centroids, "matched_area_without_b8a_detail":MATCHED,
                 "nearest_previous_window_km":distance, "between_regions_km":interregional,
                 "screened_exact_pan_counts":counts, "same_information_controls":sorted(previous_controls|new_controls),
                 "earlier_same_information_controls":sorted(previous_controls),
                 "script_and_protocol_sha256":signed,
                 "source_metadata_sha256":discovered["hls_sources"]|west["hls_sources"],
                 "communication":"North American choice set by exact eligible PAN count, pre-optical",
                 "time_utc":datetime.now(timezone.utc).isoformat()})
    write_json(LOCK,lock)
    print(checksum(LOCK), {a:len(v) for a,v in sites.items()}, distance, interregional, flush=True)


def evaluate(scene, directions, spectra, identity):
    result = route.methods_and_diagnostics(scene, directions, spectra, identity=identity)
    for official, enhanced in zip(result["overlap_folds"], footprint.compare(scene, result, directions), strict=True):
        if (official["quadrant"], official["n"]) != (enhanced["quadrant"], enhanced["n"]):
            raise ValueError("All control methods require the same receiving area")
        official["limited_donor_scores"]["32"].update(enhanced["limited_donor_scores"]["32"])
    return result


def summarize(rows, locked):
    with patch.multiple(route, CANDIDATE=CANDIDATE, MATCHED=MATCHED):
        verdict = route.summarize(rows, locked)
    if not verdict.get("strongest_same_information"):
        return verdict
    report = verdict["summary"]
    points = report["mean_date_scores"]
    previous = locked["earlier_same_information_controls"]
    earlier = {m:min(previous, key=lambda k:points[k][m]) for m in ("nir_mae", "ndvi_mae", "nirv_mae")}
    tests = report["contrasts_to_primary_method"]
    chosen = verdict["checks"]
    def all_areas_positive(e):
        return rules.supported_gain(e) and min(e["average_by_area"].values()) > 0.
    chosen.update({
        "area_integration_beats_matched_bilinear_nir": rules.nir_advantage(
            tests[OLD_NO_WARP]["nir_mae"], report["n_dates"], locked["nir_date_win_fraction"]),
        "narrow_nir_leads_strongest_earlier_same_inputs": rules.nir_advantage(
            tests[earlier["nir_mae"]]["nir_mae"], report["n_dates"], locked["nir_date_win_fraction"]),
        "real_pan_coarse_branch_improves_red_vs_matched_no_pan": all_areas_positive(
            tests[footprint.AREA_NO_PAN]["red_mae"]),
    })
    verdict["earlier_strongest_same_information"] = earlier
    return verdict


def score():
    with alternate_paths():
        locked, inputs, geometry = route.cases()
    spectral = pd.read_csv(REFERENCE)
    records = []
    for (region,day), scene in inputs.items():
        tag=f"{region}:{day}"
        identity={"area":region, "day":day}
        if tag in geometry["measured"]:
            row=evaluate(scene,geometry["measured"][tag],spectral,identity)
        else:
            row=identity|{"site":region, "exclusion":geometry["missing"].get(tag,"unavailable"), "overlap_folds":[]}
        row.update({name:scene[name] for name in ("landsat_platform","sentinel_platform","landsat","sentinel")})
        records.append(row)
        print(region,day,len(row["overlap_folds"]),flush=True)
    result=summarize(records,locked)
    write_json(OUT,{"freeze_sha256":checksum(LOCK), "operation":CANDIDATE, "all_frozen_dates":records,
                    "state":"all_registered_checks_pass" if all(result["checks"].values()) else "registered_checks_incomplete"}
                   | result)
    print({a:x["n_dates"] for a,x in result["regions"].items()},result["checks"],flush=True)


def recompare(left, right):
    compare_scientific_result(".json", json.dumps(left).encode(), json.dumps(right).encode())


def replay():
    with alternate_paths():
        locked, inputs, geometry = route.cases()
    frozen = json.loads(OUT.read_bytes())
    verify_source(LOCK,frozen["freeze_sha256"])
    spectra = pd.read_csv(REFERENCE)
    repeated, checked_raw, remeasured = [], 0, 0
    for row in frozen["all_frozen_dates"]:
        key = row["site"], row["day"]
        tag = ":".join(key)
        if tag not in geometry["measured"]:
            repeated.append(row)
            continue
        case = inputs[key]
        green, pan = geometry["green"][tag], geometry["source_crops"][tag]
        for receipt in (*with_asset_receipts(case), green, *pan.values()):
            verify_source(ROOT/receipt["path"],receipt["sha256"])
            checked_raw += 1
        directions = route.original_displacement(case,green,pan)
        recompare(directions,geometry["measured"][tag])
        data = evaluate(case,directions,spectra,row)
        recompare({k:row[k] for k in data},data)
        repeated.append(row|data)
        remeasured += 1
    summary=summarize(repeated,locked)
    recompare(summary,{k:frozen[k] for k in summary})
    issued={}
    for area in sorted(locked["sites"]):
        candidates=[r for r in repeated if r["area"]==area and r["overlap_folds"]]
        if not candidates:
            continue
        row=max(candidates,key=lambda r:sum(x["n"] for x in r["overlap_folds"]))
        key=(row["site"],row["day"])
        issued[area]=product.issue(inputs[key],geometry["measured"][":".join(key)],row,MAPS)
    write_json(REPLAY,{"freeze_sha256":checksum(LOCK),"verified_checks":summary["checks"],"dates_remeasured":remeasured,
                       "original_hashes_rechecked":checked_raw,"sample_products":issued})
    print(remeasured,checked_raw,list(issued),flush=True)


def download(activity):
    with alternate_paths():
        if activity=="collect-hls":
            with route.settings():
                route.hls_transfer.collect_hls()
        else:
            {"collect-pan":route.acquire_pan,"align":route.align}[activity]()


def audit_sources():
    with alternate_paths(), patch.object(provenance,"OUT",PROVENANCE):
        provenance.audit()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    handlers={"freeze":freeze,"score":score,"replay":replay,"provenance":audit_sources}
    cli.add_argument("action", choices=tuple(handlers)+("collect-pan","collect-hls","align"))
    action=cli.parse_args().action
    if action in handlers:
        handlers[action]()
    else:
        download(action)
