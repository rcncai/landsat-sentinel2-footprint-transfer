"""Screen two new high-relief regions without opening any score-bearing reflectance."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from unittest.mock import patch

import requests

from hls_v5_products import checksum, credentials
from hls_v6_bioscape_hls_witness import read
from hls_v6_bioscape_terrain_transfer import OUTPUT as PILOT
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
import hls_v6_landsat8_collection1_source as archived
import hls_v6_landsat8_c1_c2_native_ties as ties
import hls_v6_landsat8_c1_native_ties_recovery as recovery
import hls_v6_prospective_quality as quality
from scientific_replay import verify_source


CENTERS = {"southern_appalachian_forest":(-83.17,35.612), "southern_carpathian_forest":(24.90,45.505)}
YEARS = (2017,2018,2019,2020,2021)
FOLDER = R6/"relief_prospective_ancillary"
LOCK = RESULTS/"PAN_AREA_RELIEF_NEW_SITE_NOMINATIONS.json"
INVENTORY = RESULTS/"PAN_AREA_RELIEF_PROSPECTIVE_METADATA.json"
OUT = RESULTS/"PAN_AREA_RELIEF_PROSPECTIVE_ANCILLARY.json"
NATIVE = RESULTS/"PAN_AREA_RELIEF_BLIND_NATIVE_PAN_TIES.json"


def nomination():
    history, files = archived.earlier.historical_centers()
    history.update(archived.recent.read(archived.recent.PLAN)["locations"])
    previous = {k:min((archived.GEODESIC.inv(*center,*loc)[2]/1000.,site) for site,loc in history.items())
                for k,center in CENTERS.items()}
    if min(v[0] for v in previous.values()) < 150.:
        raise ValueError("A new registered terrain window is too close to the opened cohorts")
    manifest = {"scope":"Prospective separate geography intake only, no optical scoring or post-selection by reflectance performance",
                "new_regions":{k:list(v) for k,v in CENTERS.items()},"years":list(YEARS),
                "nearest_previous_km_and_site":{k:list(v) for k,v in previous.items()},
                "historical_centers_sha256":files,"matched_terrain_pilot_sha256":checksum(PILOT),
                "acquisition":"Use only metadata, official Fmask and view/solar angles, original public LC08 tier 1 PAN linkage and measured geometric availability. Product code and inferential thresholds must be frozen independently later before opening any held out target pixels.",
                "product_direction":"Test differential terrain illumination as an additive observation mechanism with each fair strongest same-input comparator. Preserve the registered HLS objective and all earlier validations."}
    if LOCK.exists():
        if manifest != read(LOCK):
            raise ValueError("The blind prospective nominations or their source records changed")
    else:
        write_json(LOCK,manifest)


def select():
    nomination()
    with ThreadPoolExecutor(max_workers=8) as pool:
        planned = [pool.submit(archived.listed_pairs, site, year, CENTERS[site]) for site,year in product(CENTERS,YEARS)]
        runs = [future.result() for future in planned]
    shelves = {path.relative_to(ROOT).as_posix():checksum(path) for _,path in runs}
    agenda = [row for entries,_ in runs for _,row,_,_ in entries]
    counts = {k:sum(x["area"]==k for x in agenda) for k in CENTERS}
    write_json(INVENTORY,{"nomination_sha256":checksum(LOCK),"status":"same-day scene catalogue complete, zero target reflectance pixels and zero PAN pixels read",
                          "hls_stac_records_sha256":shelves,"metadata_pair_counts":counts,"dates":agenda})
    print("Nominal Landsat 8 / Sentinel same-day pairs",counts,flush=True)


def qualify():
    registration = read(INVENTORY)
    verify_source(LOCK,registration["nomination_sha256"])
    items = {}
    for p,h in registration["hls_stac_records_sha256"].items():
        verify_source(ROOT/p,h)
        items.update((r["id"],r) for r in read(ROOT/p)["records"])
    plans = [(row,items[row["landsat"]],items[row["sentinel"]]) for row in registration["dates"]]
    tokens = credentials([(r["day"],r["nominated_gap_minutes"],l,s) for r,l,s in plans])
    FOLDER.mkdir(parents=True,exist_ok=True)
    rows = []
    errors = []

    def save_snapshot():
        by_site = quality.summarize(rows)
        for site,details in by_site.items():
            details["real_public_candidates"] = sum(bool(r.get("collection1_candidates")) for r in rows if r["area"]==site)
        write_json(OUT,{"metadata_sha256":checksum(INVENTORY),"n_screened":len(rows),"n_required":len(plans),
                        "pan_values_opened":0,"target_pixels_opened":0,"areas":by_site,"records":sorted(rows,key=lambda x:(x["area"],x["day"])),"errors":errors})

    with patch.multiple(quality,DATA=FOLDER,crop=archived.earlier.masked_grid_crop), patch.object(quality.recent,"AREAS",CENTERS):
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(archived.qualify,row,l,s,tokens):row for row,l,s in plans}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    rows.append(future.result())
                except (OSError, ValueError, KeyError, requests.RequestException) as issue:
                    errors.append({"area":row["area"],"day":row["day"],"kind":type(issue).__name__})
                save_snapshot()
    print(read(OUT)["areas"],flush=True)


def native_pan():
    quality_result = read(OUT)
    verify_source(INVENTORY,quality_result["metadata_sha256"])
    if quality_result["n_screened"] != quality_result["n_required"]:
        raise ValueError("The public HLS coverage screen has not finished")
    geography = read(LOCK)["new_regions"]
    candidates = [r for r in quality_result["records"] if r["ancillary_qualification"].get("possible_held_quadrants",0)>0]
    data = FOLDER/"native_c2_visible_paired"
    original = FOLDER/"original_c1_crops"
    for path in (data,original,data/"source_stac",data/"wide"):
        path.mkdir(parents=True,exist_ok=True)

    def execute(row):
        area,day = row["area"],row["day"]
        try:
            return ties.align_blind(row,geography[area])
        except (OSError, KeyError, ValueError,requests.RequestException) as failure:
            status = str(failure)[:170] if type(failure) is ValueError else type(failure).__name__
            if isinstance(failure,requests.HTTPError) and failure.response is not None:
                from urllib.parse import urlsplit
                status = f"HTTP {failure.response.status_code} at {urlsplit(failure.response.url).netloc}"
            return {"area":area,"day":day,"status":"unqualified_native_visible_geometry","reason":status}

    def save(observations):
        counts = {site:sum(r["area"]==site and r["status"]=="actual_independent_native_blue_green_test"
                           for r in observations) for site in geography}
        write_json(NATIVE,{"ancillary_sha256":checksum(OUT),"script_sha256":checksum(Path(__file__)),"n" :len(observations),
                           "n_qualified_pre_pan":len(candidates),"n_verified_native_source_cases":counts,
                           "target_red_or_nir_values_opened":0,"records":observations})

    with patch.object(ties,"DATA",data), patch.object(ties.earlier,"DATA",original), \
            patch.object(ties.official,"STAC_RECORDS",data/"source_stac"), patch.object(recovery,"WIDE",data/"wide"):
        retained = read(NATIVE) if NATIVE.exists() else None
        if retained is not None:
            verify_source(OUT,retained["ancillary_sha256"])
        results = [] if retained is None else [row for row in retained["records"] if row["status"]=="actual_independent_native_blue_green_test"]
        known = {(row["area"],row["day"]) for row in results}
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {pool.submit(execute,row):row for row in candidates if (row["area"],row["day"]) not in known}
            for item in as_completed(pending):
                value = item.result()
                results.append(value)
                print(value["area"],value["day"],value["status"],value.get("reason",""),flush=True)
                save(results)
        for i,previous in enumerate(results):
            if previous.get("reason") not in (recovery.MISSING,recovery.LOW_SUPPORT):
                continue
            row = next(r for r in candidates if (r["area"],r["day"])==(previous["area"],previous["day"]))
            try:
                results[i] = recovery.recover(row,previous,geography[row["area"]])
            except (OSError, KeyError, ValueError,requests.RequestException) as failure:
                previous["followup_reason"] = type(failure).__name__
            save(results)
    print(read(NATIVE)["n_verified_native_source_cases"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan","qualify","pan"))
    operations = {"scan":select,"qualify":qualify,"pan":native_pan}
    operations[parser.parse_args().stage]()
