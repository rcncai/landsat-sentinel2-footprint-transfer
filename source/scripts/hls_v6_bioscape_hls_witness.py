"""Match fixed BioSCape observations to the original HLS pixel windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch

import requests
from shapely.geometry import Point, shape

import hls_v6_airborne_response_sources as source
import hls_v6_airborne_response_windows as windows
from hls_v5_products import checksum, credentials, crop
import hls_v6_external_geometry_recovery as geometry
from hls_v6_inputs import ROOT, write_json
from scientific_replay import verify_source


FREEZE = source.OUT / "BIOSCAPE_THREE_SENSOR_PILOT_FREEZE.json"
AIRBORNE = source.OUT / "BIOSCAPE_AIRBORNE_RANGE_RECEIPTS.json"
HLS = source.OUT / "BIOSCAPE_HLS_WINDOW_RECEIPTS.json"
VEGETATION_FILES = tuple(source.OUT / f"BIOSCAPE_VEGETATION_{n}.json" for n in (
    "WITNESS_FREEZE", "AIRBORNE_RANGE_RECEIPTS", "HLS_WINDOW_RECEIPTS"))
PATCH = source.DATA / "hls"
RAW_PATCH = source.DATA / "hls_raw"
DAY = "2023-11-15"
PC = "https://planetarycomputer.microsoft.com/api/stac/v1/collections"
OPTICAL = {"l": ("B03", "B04", "B05", "Fmask"), "s": ("B03", "B04", "B08", "B8A", "Fmask")}
ANGLE = ("SZA", "VZA", "SAA", "VAA")
WINDOW_PIXELS = 36


def read(path):
    return json.loads(path.read_bytes())


def receipt(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": checksum(path), "bytes": path.stat().st_size}


def capture_airborne(freeze, output):
    def original(case):
        file = source.OUT / f"{case['identifier']}_spectral_window_receipt.json"
        if file.is_file():
            observed = read(file)
            if observed["url"] != case["url"]:
                raise ValueError("The cached native airborne source was not registered")
            verify_source(ROOT / observed["path"], observed["sha256"])
            return observed
        with source.remote(case["url"], 22_000_000) as stream:
            book = {"identifier": case["identifier"], "kind": "aviris", "url": case["url"],
                    "documentation": source.NASA_DOCUMENT, "source_etag": stream.etag, "source_bytes": stream.size}
        observed = windows.sample(book)
        print(case["identifier"], observed["cube_shape"], observed["actual_range_bytes_requested"], flush=True)
        return observed

    cases = read(freeze)["cases"]
    if not cases:
        raise ValueError("There are no fixed airborne cases for this stage")
    with ThreadPoolExecutor(max_workers=min(len(cases), 2)) as pool:
        records = list(pool.map(original, cases))
    write_json(output, {"freeze_sha256": checksum(freeze), "records": records})


def acquisition_rows(freeze, airborne_file):
    locked = read(freeze)
    incoming = read(airborne_file)
    verify_source(freeze, incoming["freeze_sha256"])
    airborne = {r["identifier"]: r for r in incoming["records"]}
    for case in locked["cases"]:
        name = case["identifier"]
        original = airborne[name]
        verify_source(ROOT / original["path"], original["sha256"])
        center = tuple(original["centre_longitude_latitude"])
        if original["url"] != case["url"]:
            raise ValueError(f"Unregistered original airborne granule {name}")
        yield case, center


def hls_item(side, planned, center):
    uri = f"{PC}/hls2-{side}30/items/{planned['id']}"
    path = source.DATA / f"{planned['id']}_stac.json"
    if not path.is_file():
        with requests.get(uri, timeout=(8, 22)) as response:
            response.raise_for_status()
            write_json(path, response.json())
    item = read(path)
    if item["id"] != planned["id"] or any(item["properties"][key] != planned[key] for key in ("platform", "datetime")):
        raise ValueError(f"HLS record changed for {planned['id']}")
    if not shape(item["geometry"]).covers(Point(*center)):
        raise ValueError(f"The actual airborne window is outside {planned['id']}")
    return item, receipt(path) | {"stac_url": uri}


def capture_hls(freeze, airborne, output):
    PATCH.mkdir(parents=True, exist_ok=True)
    RAW_PATCH.mkdir(parents=True, exist_ok=True)
    reports = []
    for case, center in acquisition_rows(freeze, airborne):
        name = case["identifier"]
        items, stac = {}, {}
        for side, planned in case["satellite"].items():
            items[side], stac[side] = hls_item(side, planned, center)
        access = credentials([(DAY, 0, items["l"], items["s"])])
        common = {"center": center, "path_root": ROOT, "window_size": WINDOW_PIXELS}
        with ThreadPoolExecutor(max_workers=6) as pool:
            pending = [pool.submit(crop, name, DAY, side, band, items[side], access,
                                   destination=RAW_PATCH, **common)
                       for side, bands in OPTICAL.items() for band in bands]
            optical = [p.result() for p in pending]
        if any(r["status"] != "ok" for r in optical):
            report = {"identifier": name, "status": "incomplete_optical", "center": center,
                      "stac": stac, "layers": optical}
        else:
            with patch.object(geometry, "ORIGINAL", RAW_PATCH), ThreadPoolExecutor(max_workers=4) as pool:
                pending = [pool.submit(geometry.update, name, DAY, side, band, item, access,
                                       destination=PATCH, **common)
                           for side, item in items.items() for band in ANGLE]
                angles = [p.result() for p in pending]
            report = {"identifier": name, "status": "optical_complete", "center": center,
                      "stac": stac, "layers": optical + angles}
        reports.append(report)
        write_json(output, {"freeze_sha256": checksum(freeze), "airborne_receipt_sha256": checksum(airborne),
                            "records": reports})
        print(name, report["status"], [(r["side"], r["band"], r.get("error")) for r in report["layers"]
                                      if r["status"] != "ok"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["acquire-airborne", "acquire-hls", "acquire-all"])
    parser.add_argument("--vegetation", action="store_true")
    options = parser.parse_args()
    lock, airborne, hls = VEGETATION_FILES if options.vegetation else (FREEZE, AIRBORNE, HLS)
    if options.stage in ("acquire-airborne", "acquire-all"):
        capture_airborne(lock, airborne)
    if options.stage in ("acquire-hls", "acquire-all"):
        capture_hls(lock, airborne, hls)
