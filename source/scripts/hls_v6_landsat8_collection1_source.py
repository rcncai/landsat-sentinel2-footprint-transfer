"""Find public Collection 1 PAN files for real Landsat 8 scenes in HLS v2."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import requests
from pyproj import Geod

import hls_v6_area_native_fresh_screen as earlier
import hls_v6_prospective_quality as quality
import hls_v6_sedoo_pan_cohort as recent
from hls_v5_products import checksum, credentials
from hls_v6_inputs import R6, RESULTS, ROOT, available_pairs, get_catalogue, timestamp_id, write_json
from scientific_replay import verify_source


ORIGIN = "https://storage.googleapis.com/gcp-public-data-landsat/"
OBJECTS = "https://storage.googleapis.com/storage/v1/b/gcp-public-data-landsat/o"
DATA = R6 / "landsat8_c1_independent_quality"
FIRST = RESULTS / "PAN_AREA_LANDSAT8_C1_SOURCE_SCREEN.json"
OUT = RESULTS / "PAN_AREA_LANDSAT8_C1_SOURCE_SCREEN_EXPANDED.json"
DATES = (2017, 2018, 2019, 2020, 2021)
NOMINATED = {"finger_lakes_ny": (-77.33, 42.72), "middle_ebro": (.36, 41.64), "central_uruguay": (-56.36, -33.72),
             "lower_bavaria": (12., 48.64), "arkansas_grand_prairie": (-91.62, 34.51), "north_otago": (170.43, -45.10)}
GEODESIC = Geod(ellps="WGS84")


def nearest():
    points, receipts = earlier.historical_centers()
    points.update(recent.read(recent.PLAN)["locations"])
    distances = {a: min((GEODESIC.inv(*center, *previous)[2] / 1000., name) for name, previous in points.items())
                 for a, center in NOMINATED.items()}
    print("geographic distances", distances, flush=True)
    return {name: NOMINATED[name] for name, (distance, _) in distances.items() if distance >= 150}, distances, receipts


def public_scene(level1):
    camera, proc, pathrow, acquired, _, generation, tier = level1.split("_")
    if (camera, proc, generation, tier) != ("LC08", "L1TP", "02", "T1"):
        return None
    path, row = pathrow[:3], pathrow[3:]
    prefix = f"LC08/01/{path}/{row}/LC08_L1TP_{pathrow}_{acquired}_"
    with requests.get(OBJECTS, params={"prefix": prefix, "delimiter": "/", "maxResults": 50,
                                      "fields": "prefixes,nextPageToken"}, timeout=(8, 20)) as result:
        result.raise_for_status()
        found = result.json()
    if found.get("nextPageToken"):
        raise ValueError("An exact WRS-day look-up unexpectedly returned excess source versions")
    legal = [entry for entry in found.get("prefixes", []) if entry.endswith("_01_T1/")]
    if len(legal) != 1:
        return None
    directory = legal[0]
    name = directory.rstrip("/").split("/")[-1]
    links = {suffix: f"{ORIGIN}{directory}{name}_{suffix}" for suffix in ("B8.TIF", "B2.TIF", "B3.TIF", "MTL.txt", "BQA.TIF")}
    return {"original_acquisition_collection2": level1, "official_collection1_tier1": name, "google_objects": links}


def listed_pairs(region, year, center):
    period = (f"{year}-01-01", f"{year}-12-31")
    branch = f"pan_l8_c1_{year}"
    for attempt in range(3):
        try:
            catalog = get_catalogue(region, region=(center, period), branch=branch)
            break
        except requests.RequestException:
            if attempt == 2:
                raise
    receipt = R6 / f"stac_{branch}_{region}.json"
    pairs = [items[1] for items in available_pairs(catalog, region, location=center).values()
             if items[1][2]["properties"]["platform"] == "landsat-8"]
    real = [(region, {"area": region, "day": day, "landsat": l30["id"], "sentinel": s30["id"],
                      "landsat_platform": "landsat-8", "sentinel_platform": s30["properties"]["platform"],
                      "nominated_gap_minutes": gap, "true_granule_gap_minutes": abs((timestamp_id(l30) - timestamp_id(s30)).total_seconds()) / 60.,
                      "eo_cloud_sum": l30["properties"]["eo:cloud_cover"] + s30["properties"]["eo:cloud_cover"]}, l30, s30)
            for day, gap, l30, s30 in pairs]
    return real, receipt


def qualify(row, l30, s30, tokens):
    source = earlier.landsat.stable_source(row["area"], row, l30, tokens)
    matched = [p for level in source["level1_candidates"] if (p := public_scene(level["level1_scene"])) is not None]
    if not matched:
        return row | {"exact_source_header": source, "collection1_candidates": [], "layers": [],
                      "ancillary_qualification": {"status": "no_matching_public_collection1_tier1"}}
    entry = row | {"landsat_level1_scene": matched[0]["original_acquisition_collection2"]}
    result = quality.collect((entry, l30, s30), tokens)
    return result | {"exact_source_header": source, "collection1_candidates": matched}


def source_probe():
    if OUT.exists():
        raise FileExistsError(OUT)
    centers, distances, earlier_geometry = nearest()
    previous = json.loads(FIRST.read_bytes()) if FIRST.exists() else {"source_metadata_sha256": {}, "records": []}
    for name, digest in previous["source_metadata_sha256"].items():
        verify_source(ROOT / name, digest)
    years = (2021,) if previous["source_metadata_sha256"] else DATES
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = [pool.submit(listed_pairs, a, year, centers[a]) for a, year in product(centers, years)]
        results = [item.result() for item in pending]
    all_pairs = [item for pairs, _ in results for item in pairs]
    print("same-day valid HLS Landsat 8", {k: sum(a == k for a, *_ in all_pairs) for k in centers}, flush=True)
    tokens = credentials([(row["day"], row["nominated_gap_minutes"], l30, s30) for _, row, l30, s30 in all_pairs])
    DATA.mkdir(exist_ok=True)
    with patch.multiple(quality, DATA=DATA, crop=earlier.masked_grid_crop), patch.object(quality.recent, "AREAS", centers):
        with ThreadPoolExecutor(max_workers=7) as pool:
            pending = [pool.submit(qualify, row, l30, s30, tokens) for _, row, l30, s30 in all_pairs]
            qualified = previous["records"] + [item.result() for item in pending]
        counts = quality.summarize(qualified)
    for area, summary in counts.items():
        summary["n_with_public_collection1_counterpart"] = sum(bool(row["collection1_candidates"]) for row in qualified if row["area"] == area)
    report = {"scope": "nontarget official HLS heads, quality masks, angles and public Landsat 8 Collection 1 inventory",
              "registered_utc": datetime.now(timezone.utc).isoformat(), "pan_values_opened": 0, "target_red_or_nir_values_opened": 0,
              "earlier_centers_sha256": earlier_geometry, "earlier_public_pan_plan_sha256": checksum(recent.PLAN),
              "source_metadata_sha256": previous["source_metadata_sha256"] |
              {file.relative_to(ROOT).as_posix(): checksum(file) for _, file in results},
              "centers": centers, "nearest_past_region_km": distances, "areas": counts, "records": qualified,
              "script_sha256": checksum(Path(__file__))}
    write_json(OUT, report)
    print(counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    source_probe()
