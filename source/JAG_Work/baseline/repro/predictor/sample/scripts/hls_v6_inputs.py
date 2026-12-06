"""Acquire reproducible HLS development scenes without reading held-out locations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin
import json

import pandas as pd
import requests
from shapely.geometry import Point, shape

from hls_v5_products import LAYERS as V5_LAYERS, checksum, credentials, crop


ROOT = Path(__file__).resolve().parents[1]
R5 = ROOT / "data/raw/hls_bandpass_v5"
R6 = ROOT / "data/raw/hls_v6"
WINDOWS = R6 / "hls_native_windows"
RESULTS = ROOT / "results/hls_v6"
SOURCE_PROTOCOL = RESULTS / "DEVELOPMENT_DATA_PROTOCOL.md"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
HLS = ("hls2-l30", "hls2-s30")
CANDIDATES = {
    "julich": ((6.41, 50.91), ("2023-04-01", "2025-10-31")),
    "konz": ((-96.56227, 39.10070), ("2023-04-01", "2024-10-31")),
    "cper": ((-104.74455, 40.81297), ("2023-04-01", "2024-10-31")),
    "harv": ((-72.17562, 42.53562), ("2023-04-01", "2024-10-31")),
}
ADDITIONAL = {"l": ("B01", "B02", "B03", "B06", "B07", "SAA", "VAA"),
              "s": ("B01", "B02", "B05", "B06", "B07", "B08", "B11", "B12", "SAA", "VAA")}
SENSORS = {"l": ("landsat-8", "landsat-9"), "s": ("sentinel-2a", "sentinel-2b")}


def write_json(path, payload):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    pending.replace(path)


def get_catalogue(area, *, region=None, branch="dev"):
    path = R6 / f"stac_{branch}_{area}.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    (x, y), (begin, end) = CANDIDATES[area] if region is None else region
    params = {"collections": ",".join(HLS), "bbox": ",".join(f"{n:.6f}" for n in (x-.03, y-.03, x+.03, y+.03)),
              "datetime": f"{begin}T00:00:00Z/{end}T23:59:59Z", "limit": 100}
    links, records, url = [], [], STAC
    next_params = params
    while url:
        if len(links) >= 12:
            raise RuntimeError(f"Public HLS STAC pagination exceeded acquisition limit for {area}")
        with requests.get(url, params=next_params, timeout=(10, 28)) as result:
            result.raise_for_status()
            page = result.json()
            if result.url in links:
                raise RuntimeError(f"Repeated STAC page for {area}")
            links.append(result.url)
            records.extend(page["features"])
            following = next((item for item in page["links"] if item["rel"]=="next"), None)
            url = urljoin(result.url, following["href"]) if following else None
            next_params = None
    payload = {"area": area, "query": params, "pages": links, "records": records}
    write_json(path, payload)
    return payload


def timestamp_id(item):
    code = item["id"].split(".")[3]
    return datetime.strptime(code, "%Y%jT%H%M%S").replace(tzinfo=timezone.utc)


def available_pairs(catalogue, area, *, location=None):
    center = Point(*(CANDIDATES[area][0] if location is None else location))
    items = {}
    for index, side in enumerate(("l", "s")):
        items[side] = [
            item for item in catalogue["records"] if item["collection"] == HLS[index] and item["id"].endswith(".v2.0")
            and item["properties"]["platform"] in SENSORS[side] and item["properties"]["eo:cloud_cover"] <= 65
            and shape(item["geometry"]).covers(center) and set(V5_LAYERS[side]+ADDITIONAL[side]).issubset(item["assets"])
        ]
    choose = {}
    for l in items["l"]:
        l_time = pd.Timestamp(l["properties"]["datetime"])
        day = timestamp_id(l).date().isoformat()
        for s in items["s"]:
            if l["id"].split(".")[2] != s["id"].split(".")[2] or timestamp_id(s).date().isoformat() != day:
                continue
            s_time = pd.Timestamp(s["properties"]["datetime"])
            metadata_gap = abs((l_time-s_time).total_seconds()/60)
            granule_gap = abs((timestamp_id(l)-timestamp_id(s)).total_seconds()/60)
            if max(metadata_gap, granule_gap) > 45:
                continue
            rank = (l["properties"]["eo:cloud_cover"] + s["properties"]["eo:cloud_cover"],
                    max(metadata_gap, granule_gap), l["id"], s["id"])
            pair = (day, metadata_gap, l, s)
            if day not in choose or rank < choose[day][0]:
                choose[day] = rank, pair
    return choose


def choose_development(catalogue, area):
    candidates = available_pairs(catalogue, area)
    season = {}
    for day, row in candidates.items():
        year, month, _ = map(int, day.split("-"))
        if month < 4 or month > 10 or (area=="julich" and day in ("2024-06-25", "2024-10-23")):
            continue
        key = (year, (month-4)//3)
        if key not in season or row[0] < season[key][0]:
            season[key] = row
    selected = sorted(value[1] for value in season.values())
    return selected, len(candidates)


def original_julich():
    archive = json.loads((R5 / "stac_catalog_julich.json").read_bytes())["records"]
    lookup = {item["id"]: item for item in archive}
    old = json.loads((ROOT / "results/hls_bandpass_v5/development_native_product_manifest.json").read_bytes())["pairs"]
    primary = [(row["day"], row["minutes"], lookup[row["landsat"]], lookup[row["sentinel"]]) for row in old]
    inherited = {
        row["day"]: [item | {"path": (R5.relative_to(ROOT) / item["path"]).as_posix()} for item in row["layers"]]
        for row in old
    }
    return primary, inherited


def collect(phase):
    RESULTS.mkdir(parents=True, exist_ok=True)
    R6.mkdir(parents=True, exist_ok=True)
    chosen, candidates, inherited = {}, {}, {}
    if phase == "original":
        chosen["julich"], inherited = original_julich()
    else:
        with ThreadPoolExecutor(max_workers=len(CANDIDATES)) as pool:
            catalogs = dict(zip(CANDIDATES, pool.map(get_catalogue, CANDIDATES), strict=True))
        for area, catalog in catalogs.items():
            chosen[area], candidates[area] = choose_development(catalog, area)
            print(area, "schema-valid paired days", candidates[area], "frozen downloads", len(chosen[area]), flush=True)
    manifest = {"phase": phase, "protocol_sha256": checksum(SOURCE_PROTOCOL), "eligible_metadata": candidates,
                "selection": {name: [{"day": d, "l": l["id"], "s": s["id"]} for d, _, l, s in keys]
                              for name, keys in chosen.items()}}
    write_json(RESULTS / f"{phase}_fixed_native_selection.json", manifest)
    if not any(chosen.values()):
        return

    WINDOWS.mkdir(exist_ok=True)
    tokens = credentials([row for group in chosen.values() for row in group])
    layers = ADDITIONAL if phase=="original" else {side: V5_LAYERS[side]+ADDITIONAL[side] for side in ("l", "s")}
    complete = []
    with ThreadPoolExecutor(max_workers=14) as pool:
        work = []
        for area, pairs in chosen.items():
            for day, gap, l_item, s_item in pairs:
                jobs = [
                    pool.submit(crop, area, day, side, band, item, tokens, destination=WINDOWS,
                                center=CANDIDATES[area][0], path_root=ROOT)
                    for side, item in (("l", l_item), ("s", s_item)) for band in layers[side]
                ]
                work.append((area, day, gap, l_item, s_item, jobs))
        for area, day, gap, l_item, s_item, jobs in work:
            sources = inherited.get(day, []) + [job.result() for job in jobs]
            complete.append({
                "area": area, "day": day, "minutes": gap, "granule_minutes": abs((timestamp_id(l_item)-timestamp_id(s_item)).total_seconds()/60),
                "landsat": l_item["id"], "sentinel": s_item["id"], "landsat_platform": l_item["properties"]["platform"],
                "sentinel_platform": s_item["properties"]["platform"], "layers": sources,
            })
            write_json(RESULTS / f"{phase}_native_manifest.json", manifest | {"pairs": complete})
            print(area, day, sum(x["status"]=="ok" for x in sources), "/", len(sources), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("original", "expanded"))
    collect(parser.parse_args().phase)
