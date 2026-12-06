"""Screen fresh published PAN locations and possibly matched RadCalNet sites."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BufferedReader
import json
from zipfile import ZipFile

from hashlib import sha256
from pyproj import Transformer

from acquire_goes_albedo import SceneRanges
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, available_pairs, get_catalogue, write_json
from hls_v6_pan_registration_probe import index_rows
import hls_v6_pan_archive_catalogue as public
import hls_v6_pan_panel_screen as screen


TRAIN = "https://zenodo.org/records/15471890/files/ls2s2_train.zip?download=1"
TRAIN_SIZE = 53_804_153_568
ARCHIVE = RESULTS / "PARETO_PAN_ARCHIVE_INDEX.json"
SCREEN = RESULTS / "PARETO_HLS_METADATA_SCREEN.json"
GROUND = RESULTS / "PARETO_RADCALNET_ELIGIBILITY.json"
GROUPS = {
    "western_iberia": ("30SUF", "30SUG", "30SUH", "30SVF", "30SVG", "30SVH"),
    "danube_alpine_foreland": ("32UNA", "32UNU", "32UNV", "32UPA", "32UPV", "32UMU", "32UMV", "32UPU"),
    "western_balkans": ("34TEQ", "34TER", "34TES"),
    "west_african_lowlands": ("30NUM", "30NVL", "30NVM"),
    "amazon_foothills": ("22NBK", "22NCL"),
    "scandinavia_additional": ("33VVK", "33VWK"),
    "western_france": ("31TCK", "31TDJ", "31TDK", "31TEJ", "31TEK"),
    "northern_italian_lowlands": ("32TNT", "32TPT"),
}
SITES = {
    "railroad_valley": (-115.6900, 38.4970),
    "la_crau": (4.8640, 43.5590),
    "baotou": (109.6290, 40.8520),
    "gobabeb": (15.1190, -23.6000),
}


def index_window(region, area):
    names = region.namelist()
    suffixes = {"m": f"/{area}.json", "s": "/sentinel2/index.csv", "p": "/landsat/index_pan.csv", "l": "/landsat/index.csv"}
    named = {key: next((n for n in names if n.endswith(suffix)), None) for key, suffix in suffixes.items()}
    missing = [suffixes[k] for k in ("m", "s", "p") if named[k] is None]
    if missing:
        return None, {"missing": missing, "actual_index_members": [n for n in names if n.endswith(".csv")]}
    files = {name: region.read(name) for name in named.values() if name is not None}
    coordinates = json.loads(files[named["m"]])
    x0,y0,x1,y1 = coordinates["aoi"]
    center = Transformer.from_crs(coordinates["crs"], 4326, always_xy=True).transform(.5*(x0+x1), .5*(y0+y1))
    dates = [index_rows(files[named[k]]) for k in ("s", "p", "l") if named[k] is not None]
    identical = sorted(set.intersection(*map(set, dates)))
    return {"area": area, "center": center, "bounds": coordinates["aoi"], "epsg": coordinates["crs"],
            "source_indices": named, "original_member_sha256": {n: sha256(b).hexdigest() for n, b in files.items()},
            "dates": [{"day": d, "source_area_min_clear": min(float(obs[d]["clear_pixel_rate"]) for obs in dates)}
                      for d in identical]}, None


def inventory(source, size, split):
    output = []
    missing = []
    with SceneRanges(source, "*", size) as ranges, ZipFile(BufferedReader(ranges)) as archive:
        for child in archive.infolist():
            area = child.filename.removeprefix(f"{split}_").removesuffix(".zip")
            group = next((key for key, tiles in GROUPS.items() if area.split("_")[0] in tiles), None)
            if group is None:
                continue
            with public.open_child(ranges, child) as region:
                metadata, absent = index_window(region, area)
            if absent:
                missing.append({"archive_split": split, "area": area, **absent})
                print(group, area, "source lacks", absent["missing"], flush=True)
                continue
            output.append((group, metadata | {"archive_split": split, "archive_url": source}))
            print(group, area, len(metadata["dates"]), flush=True)
    return output, missing


def list_sources():
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(inventory, url, size, split) for url, size, split in
                ((TRAIN, TRAIN_SIZE, "train"), (public.SOURCE, public.SIZE, "test"))]
        data = [task.result() for task in runs]
    matches = [row for found, _ in data for row in found]
    missing = [entry for _, omitted in data for entry in omitted]
    groups = {key: [item for g, item in matches if g == key] for key in GROUPS}
    write_json(ARCHIVE, {"scope": "public ZIP metadata and cloud indexes only", "groups": groups, "missing_indexes": missing})


def screen_angles():
    old = screen.ARCHIVE_INDEX, screen.OUT, screen.REGIONS
    screen.ARCHIVE_INDEX, screen.OUT, screen.REGIONS = ARCHIVE, SCREEN, tuple(GROUPS)
    try:
        screen.run()
    finally:
        screen.ARCHIVE_INDEX, screen.OUT, screen.REGIONS = old


def ground_catalogue(area, center):
    path = R6 / f"stac_pareto_ground_{area}.json"
    if path.is_file():
        data = json.loads(path.read_bytes())
    else:
        data = get_catalogue(area, region=(center, ("2022-01-01", "2022-12-31")), branch="pareto_ground")
    matches = available_pairs(data, area, location=center)
    return {"center_lon_lat": center, "metadata_file": path.relative_to(ROOT).as_posix(),
            "metadata_sha256": checksum(path), "catalogue_items": len(data["records"]),
            "same_day_hls_pairs": [{"date": d, "landsat": pair[1][2]["id"], "sentinel": pair[1][3]["id"]}
                                   for d, pair in sorted(matches.items())]}


def ground():
    all_tiles = [item for rows in json.loads(ARCHIVE.read_bytes())["groups"].values() for item in rows]
    old_archive_tiles = [item for name in ("PAN_FRESH_ARCHIVE_INDEX.json", "PAN_NORTH_ARCHIVE_INDEX.json")
                         for rows in json.loads((RESULTS / name).read_bytes())["groups"].values() for item in rows]
    all_tiles.extend(old_archive_tiles)
    with ThreadPoolExecutor(max_workers=4) as pool:
        catalogues = dict(zip(SITES, pool.map(ground_catalogue, SITES, SITES.values()), strict=True))
    for site, record in catalogues.items():
        eligible = {d["date"] for d in record["same_day_hls_pairs"]}
        matches = []
        for tile in all_tiles:
            x, y = Transformer.from_crs(4326, tile["epsg"], always_xy=True).transform(*SITES[site])
            x0, y0, x1, y1 = tile["bounds"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                same = sorted(eligible & {r["day"] for r in tile["dates"]})
                matches.append({"tile": tile["area"], "coincident_archive_and_hls_dates": same})
        record["pan_archive_coverage"] = matches
        print(site, len(eligible), [(r["tile"], len(r["coincident_archive_and_hls_dates"])) for r in matches], flush=True)
    write_json(GROUND, {"population": "the four sites in Angal et al. (2026), within the verified 2022 paired PAN archive",
                        "study": "https://ntrs.nasa.gov/citations/20260008191", "sites": catalogues})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = {"index": list_sources, "angles": screen_angles, "ground": ground}
    cli.add_argument("action", choices=tasks)
    tasks[cli.parse_args().action]()
