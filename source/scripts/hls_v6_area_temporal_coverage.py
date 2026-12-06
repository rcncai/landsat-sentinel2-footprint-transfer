"""Check coverage-only eligibility for new chronological HLS validation sites."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from urllib.parse import urlsplit
from unittest.mock import patch

import pandas as pd
import rasterio

import hls_v6_area_nirv_intervals as definition
import hls_v6_area_pan_panel as sites
import hls_v6_area_pan_registered as previous
import hls_v6_blend_external as route
import hls_v6_blend_future_panel as screening
import hls_v6_blend_level1_screen as sources
import hls_v6_esri_pan_source as pan
import hls_v6_external_geometry_screen as angles
from hls_v5_products import credentials
from hls_v6_inputs import RESULTS, ROOT, timestamp_id, write_json


CENTERS = {"beauce_cereal_plain": (1.75, 48.124), "willamette_valley": (-123.14, 44.60)}
YEARS = (2020, 2021, 2022, 2023, 2024, 2025)
ANGLE_INDEX = RESULTS / "PAN_AREA_TEMPORAL_NEW_ANGLES.json"
LANDSAT_INDEX = RESULTS / "PAN_AREA_TEMPORAL_NEW_LEVEL1.json"
PAN_INDEX = RESULTS / "PAN_AREA_TEMPORAL_NEW_PAN.json"
OUT = RESULTS / "PAN_AREA_TEMPORAL_NEW_COVERAGE.json"


def chronological(dates):
    days = [date.fromisoformat(v) for v in sorted(dates)]
    periods = [(a, b, (b-a).days) for a, b in zip(days, days[1:])
               if a.year == b.year and (b-a).days <= definition.MAXIMUM_GAP]
    available, used = [], set()
    for a, b, gap in sorted(periods, key=lambda r: (r[2], r[0], r[1])):
        if a not in used and b not in used:
            available.append([a.isoformat(), b.isoformat(), gap])
            used.update((a, b))
    return available


def stable_source(a, row, l30, token):
    href = l30["assets"]["B04"]["href"]
    parts = urlsplit(href)
    key = parts.netloc.split(".")[0], parts.path.split("/")[1]
    record = {"area": a, "day": row["day"], "hls_l30": row["landsat"], "hls_s30": row["sentinel"],
              "l30_provider_header": href, "level1_candidates": []}
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="20", GDAL_HTTP_MAX_RETRY="1"):
            with rasterio.open(f"{href}?{token[key]}") as asset:
                tags = {v: asset.tags()[v] for v in ("LANDSAT_PRODUCT_ID","SENSING_TIME")}
        raw = [(source.strip(), (pd.Timestamp(when.strip())-timestamp_id(l30)).total_seconds())
               for source, when in zip(tags["LANDSAT_PRODUCT_ID"].split(";"),tags["SENSING_TIME"].split(";"),strict=True)]
    except (OSError, ValueError, KeyError) as error:
        return record | {"status": type(error).__name__}
    nearest = min(raw, key=lambda item: abs(item[1]))
    status = "available_exact_tier1" if abs(nearest[1]) < 2 and nearest[0].endswith("_T1") else "not_exact_hls_tier1"
    candidate = [{"level1_scene": nearest[0], "sensing_difference_seconds": nearest[1]}] if status == "available_exact_tier1" else []
    return record | {"status": status, "original_hls_landsat_header": tags, "level1_candidates": candidate}


def summarize(angles, identities, pan_hits=None):
    previous_centers = sites.known_centers() | json.loads(previous.LOCK.read_bytes())["centers"]
    nearest = {k: min((route.GEODESIC.inv(*p, *q)[2] / 1000, n) for n, q in previous_centers.items())
               for k, p in CENTERS.items()}
    exact = {a:[r["day"] for r in identities["level1_catalogue_candidates"]
                if r["area"]==a and r["level1_candidates"]] for a in CENTERS}
    count = {a:len(chronological(dates)) for a, dates in exact.items()}
    report = {"scope":"metadata and header only, no target reflectance opened",
              "minimum_km_to_previously_opened_sites":nearest, "centers":CENTERS,
              "date_candidates_after_angles":angles["entry_count"],"dates_from_authoritative_hls_t1_metadata":exact,
              "hls_t1_possible_nonoverlapping_intervals":{a:chronological(v) for a,v in exact.items()},
              "pan_status":"unverified provider" if pan_hits is None else "actual exact public provider identity supported"}
    if pan_hits is not None:
        dates = {a:[r["day"] for r in pan_hits["dates"]
                    if r["area"]==a and r["pan_record"]["LANDSAT_PRODUCT_ID"].endswith("_T1")] for a in CENTERS}
        report["pan_exact_date_candidates"]=dates
        report["pan_exact_candidate_intervals"]={a:chronological(v) for a,v in dates.items()}
    write_json(OUT,report)
    print({a:[len(exact[a]),n] for a,n in count.items()},report["pan_status"],flush=True)


def run():
    previous_centers = sites.known_centers() | json.loads(previous.LOCK.read_bytes())["centers"]
    nearest = {k: min((route.GEODESIC.inv(*p, *q)[2] / 1000, n) for n, q in previous_centers.items())
               for k, p in CENTERS.items()}
    if min(v[0] for v in nearest.values()) < 150:
        raise ValueError("This site has a nearby already opened area")
    if not ANGLE_INDEX.is_file():
        with patch.multiple(screening, AREAS=CENTERS, YEARS=YEARS, OUT=ANGLE_INDEX), patch.object(angles, "MAX_DATES", 60):
            screening.run()
    qualified = json.loads(ANGLE_INDEX.read_bytes())
    if not LANDSAT_INDEX.is_file():
        catalogue = {r["id"]:r for path in qualified["hls_sources"]
                     for r in json.loads((ROOT/path).read_bytes())["records"]}
        tasks = [(a,r,catalogue[r["landsat"]],catalogue[r["sentinel"]])
                 for a, records in qualified["qualified_without_pan_pixels"].items() for r in records]
        token = credentials([(r["day"],r["nominated_gap_minutes"],l,s) for _,r,l,s in tasks])
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(stable_source,a,row,l,token) for a,row,l,_ in tasks]
            identified = [job.result() for job in jobs]
        write_json(LANDSAT_INDEX, {"scope": "direct official L30 origin headers; no reflectance pixel is accessed",
                                   "hls_angular_qualification": qualified["entry_count"],
                                   "level1_catalogue_candidates": identified})
    if not PAN_INDEX.is_file():
        with patch.multiple(pan, LEVEL1=LANDSAT_INDEX, INDEX=PAN_INDEX):
            pan.index()
    hits = json.loads(PAN_INDEX.read_bytes())
    summarize(qualified,json.loads(LANDSAT_INDEX.read_bytes()),hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers-only",action="store_true")
    if parser.parse_args().headers_only:
        verified = json.loads(PAN_INDEX.read_bytes()) if PAN_INDEX.is_file() else None
        summarize(json.loads(ANGLE_INDEX.read_bytes()),json.loads(LANDSAT_INDEX.read_bytes()),verified)
    else:
        run()