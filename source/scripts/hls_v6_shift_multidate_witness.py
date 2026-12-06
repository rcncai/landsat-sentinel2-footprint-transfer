"""Qualify and score fixed actual SHIFT/HLS single-platform reflectance witnesses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests

from hls_v5_products import checksum, crop
from hls_v6_airborne_response_score import index_values, integrate, load_airborne, measure, overlap_matrix
from hls_v6_airborne_response_sources import DATA, OUT, remote
from hls_v6_airborne_response_windows import sample
from hls_v6_bioscape_hls_witness import WINDOW_PIXELS, hls_item, read
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset
from scientific_replay import verify_source


NASA_GUIDE = "https://daac.ornl.gov/SHIFT/guides/SHIFT_AVNG_L2A_RFL_V2.html"
FILES = OUT/"SHIFT_EXACT_PUBLIC_RADIOMETRY_FILES.json"
SAME_DAY = OUT/"SHIFT_SAME_DAY_SINGLE_PLATFORM_FOOTPRINTS.json"
LOCK = OUT/"SHIFT_MULTIDATE_WITNESS_FREEZE.json"
RAW = OUT/"SHIFT_ACTUAL_SOURCE_RECEIPTS.json"
RESULT = OUT/"SHIFT_MULTIDATE_WITNESS_SCORES.json"
SHIFT_DATA = DATA/"shift_original_hls"
MINUTES = 45.


def freeze():
    original = {v["site"]:v for v in read(FILES)["leaf_listings"] if v["level"]=="L2a"}
    cases = []
    for row in read(SAME_DAY)["nearest_per_day_platform"]:
        if abs(row["signed_minutes"]) > MINUTES:
            continue
        day = row["air_time"][:10]
        folder = original[row["airborne_title"]]
        scene = re.search(r"ang\d{8}t\d{6}_\d{3}",folder["site"])[0]
        matches = [f for f in folder["files"] if f.startswith(scene+"_") and f.endswith("_RFL_ORT.nc")]
        if len(matches) != 1:
            raise ValueError("The CMR flight slice does not identify a unique public orthoreflectance source")
        key = f"shift_{day.replace('-','')}_{row['hls']['platform'].replace('-','')}"
        cases.append(row | {"identifier":key,"day":day,"url":urljoin(folder["url"],matches[0])})
    desired = {"scope":"Single-satellite directional reflectance witnesses with no optical selection, adjustment or fitting. Three separate flight dates, one L30 and two S30. Preserve raw source/date and no claimed same day L30/S30 pair.",
               "acquisition_rule":"Earliest frozen nearest public intersection for each site date and platform, <=45 min public source timing. Native airborne crop selected by source coverage alone in registered scene, then verify HLS geometry before opening satellite bands.",
               "paths_sha256":{p.relative_to(ROOT).as_posix():checksum(p) for p in (FILES,SAME_DAY)},"cases":cases}
    if LOCK.exists():
        if desired != read(LOCK):
            raise ValueError("The prior SHIFT witness registration differs from the current source selection")
    else:
        write_json(LOCK,desired)
    return desired


def case_airborne(case):
    key = case["identifier"]
    local = OUT/f"{key}_spectral_window_receipt.json"
    if local.is_file():
        acquired = read(local)
        verify_source(ROOT/acquired["path"],acquired["sha256"])
        if acquired["url"] != case["url"]:
            raise ValueError("The cached SHIFT source does not match the frozen public object")
        return acquired
    for retry in range(3):
        try:
            with remote(case["url"],20_000_000) as stream:
                record = {"identifier":key,"kind":"aviris","url":case["url"],"documentation":NASA_GUIDE,
                          "source_etag":stream.etag,"source_bytes":stream.size}
            return sample(record)
        except (requests.ConnectionError,requests.Timeout):
            if retry == 2:
                raise


def capture_hls(case, original):
    key = case["identifier"]
    center = original["centre_longitude_latitude"]
    side = "l" if case["hls"]["platform"].startswith("landsat") else "s"
    planned = case["hls"]
    item, stac = hls_item(side,planned,center)
    fields = ("B03","B04","B05" if side=="l" else "B8A","Fmask","SZA","VZA","SAA","VAA")
    accounts = set()
    for k in fields:
        url = urlsplit(item["assets"][k]["href"])
        accounts.add((url.netloc.split(".")[0],url.path.split("/")[1]))
    auth = {}
    for bucket,container in accounts:
        uri = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{bucket}/{container}"
        with requests.get(uri,timeout=(8,19)) as response:
            response.raise_for_status()
            auth[bucket,container] = response.json()["token"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(lambda name:crop(key,case["day"],side,name,item,auth,destination=SHIFT_DATA,
                                    center=center,path_root=ROOT,window_size=WINDOW_PIXELS),fields))
    if any(f["status"]!="ok" for f in files):
        raise OSError(f"Required HLS assets unavailable in {key}")
    return {"side":side,"stac":stac,"layers":files}


def capture():
    config = freeze()
    SHIFT_DATA.mkdir(parents=True,exist_ok=True)

    def inspect(case):
        airborne = case_airborne(case)
        layers = capture_hls(case,airborne)
        print(case["identifier"],airborne["cube_shape"],airborne["actual_range_bytes_requested"],flush=True)
        return {"case":case,"airborne":airborne,"satellite":layers}

    with ThreadPoolExecutor(max_workers=3) as pool:
        cases = [pool.submit(inspect,r) for r in config["cases"]]
        results,errors = [],[]
        for case,pending in zip(config["cases"],cases,strict=True):
            try:
                results.append(pending.result())
            except (OSError,ValueError,KeyError,requests.RequestException) as failure:
                detail = str(failure).split("?")[0][:140]
                errors.append({"identifier":case["identifier"],"error":type(failure).__name__,"reason":detail})
                print(case["identifier"],type(failure).__name__,detail,flush=True)
    write_json(RAW,{"frozen_scope_sha256":checksum(LOCK),"records":results,"read_failures":errors})


def evaluation(entry):
    record = entry["satellite"]
    verify_source(ROOT / record["stac"]["path"],record["stac"]["sha256"])
    side = record["side"]
    red,grid = asset(record["layers"],side,"B04")
    nir,nir_grid = asset(record["layers"],side,"B05" if side=="l" else "B8A")
    flags,flag_grid = asset(record["layers"],side,"Fmask")
    if nir_grid != grid or flag_grid != grid:
        raise ValueError("The original official optics and QA at SHIFT lack matching geographic support")
    sat = index_values(red*.0001,nir*.0001)
    acquired,source = load_airborne(entry["airborne"])
    operator = overlap_matrix(source,grid)
    aircraft = index_values(*(integrate(operator,acquired[f"Landsat-8:{k}"],grid[0]) for k in ("B4","B5")))
    flags = np.nan_to_num(flags,nan=255.).astype(int)
    eligible = ((flags&63)==0) & (flags>>6<=2) & np.isfinite(aircraft).all(axis=-1)
    eligible &= np.logical_and.reduce([np.isfinite(sat).all(axis=-1),sat[...,0]>.005,sat[...,1]>.005])
    angle = {}
    for layer in ("VZA","SZA","VAA","SAA"):
        vals,geom = asset(record["layers"],side,layer)
        if geom != grid:
            raise ValueError("The original official optical and angle headers differ")
        if np.isfinite(vals[eligible]).any():
            angle[layer] = float(np.nanmedian(vals[eligible])*.01)
    veg = eligible & (aircraft[...,2]>=.45) & (aircraft[...,2]<=.90)
    k = entry["case"]["identifier"]
    return {"identifier":k,"status":"actual_directional_cross_platform_scored" if eligible.any() else "empty_clear_support",
            "actual_source_grid_metres":abs(float(source[1].a)),"reported_scene_gap_min":entry["case"]["signed_minutes"],
            "angles_on_common_support_degrees":angle,"all":measure(sat,aircraft,eligible),"vegetation":measure(sat,aircraft,veg)}


def score():
    evidence = read(RAW)
    verify_source(LOCK,evidence["frozen_scope_sha256"])
    results = [evaluation(row) for row in evidence["records"]]
    write_json(RESULT,{"raw_receipt_sha256":checksum(RAW),"script_sha256":checksum(Path(__file__)),"cases":results,
                       "read_failures":evidence["read_failures"],"scope":"Independent actual directional airborne optical validation, single HLS platform per flight day"})
    for r in results:
        print(r["identifier"],r["status"],r["all"].get("n"),r["vegetation"].get("n"),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","capture","score"))
    stages = {"freeze":freeze,"capture":capture,"score":score}
    stages[p.parse_args().stage]()
