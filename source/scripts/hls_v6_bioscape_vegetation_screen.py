"""Nominate additional BioSCape windows using only a pre-existing land-cover map."""

import json
from hashlib import sha256

import numpy as np
from pyproj import Geod
import rasterio
from rasterio.windows import Window
import requests

from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read
from hls_v6_airborne_response_sources import DATA, OUT
from hls_v6_inputs import ROOT, write_json


CATALOGUE = OUT / "BIOSCAPE_SAME_DAY_METADATA_TRIADS.json"
INITIAL = OUT / "BIOSCAPE_THREE_SENSOR_PILOT_FREEZE.json"
INVENTORY = OUT / "BIOSCAPE_VEGETATION_METADATA_SCREEN.json"
FREEZE = OUT / "BIOSCAPE_VEGETATION_WITNESS_FREEZE.json"
ESA_ROOT = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
ESA_REFERENCE = "https://esa-worldcover.org/en/data-access"
MIN_TREE = .20
DISTANCE_KM = 15.
PROJECTION = Geod(ellps="WGS84")


def distance(a, b):
    return PROJECTION.inv(*a, *b)[2] * .001


def sample_worldcover(group):
    patches = {}
    records = []
    for code, choices in group.items():
        url = f"{ESA_ROOT}ESA_WorldCover_10m_2021_v200_{code}_Map.tif"
        with requests.head(url, timeout=(8, 16)) as header:
            header.raise_for_status()
            etag = header.headers["ETag"]
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="18",
                          GDAL_HTTP_CONNECTTIMEOUT="8", GDAL_HTTP_MAX_RETRY="1"):
            with rasterio.open(url) as original:
                for case in choices:
                    lon, lat = case["centre"]
                    y, x = original.index(lon, lat)
                    half_y = int(np.ceil(240. / (111_125.*abs(original.transform.e))))
                    half_x = int(np.ceil(240. / (111_125.*np.cos(np.deg2rad(lat))*original.transform.a)))
                    win = Window(x-half_x, y-half_y, 2*half_x+1, 2*half_y+1).intersection(
                        Window(0, 0, original.width, original.height))
                    blob = original.read(1, window=win)
                    classes = {int(k): int(n) for k, n in zip(*np.unique(blob, return_counts=True), strict=True)}
                    key = case["concept"]
                    patches[key] = blob
                    records.append({"case": case, "source": url, "etag": etag, "worldcover_class_counts": classes,
                                    "sample_window": win.flatten(), "worldcover_window_sha256": sha256(blob.tobytes()).hexdigest(),
                                    "tree_fraction": classes.get(10, 0)/blob.size})
    file = DATA / "bioscape_screen_esa_worldcover_original_classes.npz"
    np.savez_compressed(file, **patches)
    return records, {"path": file.relative_to(ROOT).as_posix(), "sha256": checksum(file)}


def run():
    if FREEZE.is_file():
        raise FileExistsError(FREEZE)
    already = {r["concept"] for r in read(INITIAL)["cases"]}
    unique = {}
    for case in read(CATALOGUE)["actual_metadata_triads"]:
        if case["concept"] not in already:
            unique.setdefault(case["concept"], case)
    groups = {}
    for case in unique.values():
        lon, lat = case["centre"]
        east, south = 3*int(lon//3), 3*int(lat//3)
        groups.setdefault(f"S{abs(south):02d}E{east:03d}", []).append(case)
    surveys, source = sample_worldcover(groups)
    ordered = sorted(surveys, key=lambda row: -row["tree_fraction"])
    picks = []
    for row in ordered:
        if row["tree_fraction"] < MIN_TREE:
            break
        if any(distance(row["case"]["centre"], x["case"]["centre"]) < DISTANCE_KM for x in picks):
            continue
        picks.append(row)
        if len(picks) == 2:
            break
    write_json(INVENTORY, {"source_catalogue_sha256": checksum(CATALOGUE), "worldcover_documentation": ESA_REFERENCE,
                           "n_actual_hls_optical_windows_opened_to_nominate": 0, "worldcover_patches": source,
                           "total": len(surveys), "sorted_land_cover_records": ordered})
    write_json(FREEZE, {"scope": "Independent 2021 ESA WorldCover tree-cover stratum selection before the nominated BioSCape and HLS observations are opened. Same flight date as the initial witnesses; spatial mechanism diagnostic only.",
                        "sampling": read(INITIAL)["sampling"], "metadata_screen_sha256": checksum(INVENTORY),
                        "source_catalogue_sha256": checksum(CATALOGUE), "pre_read_selection": {"min_tree_fraction": MIN_TREE,
                        "separation_km": DISTANCE_KM, "maximum_cases": 2, "min_window_cut": "source-only coverage as first pilot"},
                        "cases": [{"identifier": f"bioscape_vegetation_{i+1}_20231115", **x["case"]} for i,x in enumerate(picks)]})
    print("ESA cover samples", len(surveys), "first fractions", [round(x["tree_fraction"], 3) for x in ordered[:6]],
          "frozen", [(x["case"]["centre"], x["tree_fraction"]) for x in picks], flush=True)


if __name__ == "__main__":
    run()
