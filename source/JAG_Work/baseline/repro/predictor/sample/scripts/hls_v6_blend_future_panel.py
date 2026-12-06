"""Qualify future HLS windows from scene metadata and instrument angles only."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from unittest.mock import patch

import hls_v6_external_geometry_screen as geometry
from hls_v5_products import checksum, credentials
from hls_v6_inputs import R6, RESULTS, ROOT, available_pairs, get_catalogue, write_json

AREAS = {"iowa_corn_belt": (-93.54,42.07), "lublin_upland": (22.83,51.16)}
YEARS = (2023, 2024)
OUT = RESULTS/"PAN_BLEND_FUTURE_HLS_ANGLE_SCREEN.json"


def retrieve(site, year):
    first,last = f"{year}-04-01",f"{year}-10-31"
    slug = f"band_blend_{year}"
    anchor = get_catalogue(site, region=(AREAS[site], (first,last)), branch=slug)
    path = R6/f"stac_{slug}_{site}.json"
    return site, (anchor, path)


def run():
    with ThreadPoolExecutor(max_workers=4) as pool:
        catalogue = list(pool.map(lambda x: retrieve(*x), [(a,y) for a in AREAS for y in YEARS]))
    scenes = {a: [] for a in AREAS}
    for a,(source,_) in catalogue:
        scenes[a].extend(available_pairs(source,a,location=AREAS[a]).values())
    print("catalogued HLS same-day pairs before angle screen", {a:len(s) for a,s in scenes.items()}, flush=True)
    auth = credentials([pair for rows in scenes.values() for _,pair in rows])
    grades = {a: [] for a in AREAS}
    with patch.object(geometry, "FRESH_AREAS", AREAS), ThreadPoolExecutor(max_workers=10) as pool:
        tasks = {pool.submit(geometry.precheck,key,a,pair,auth):a for a,rows in scenes.items() for key,pair in rows}
        for run in as_completed(tasks):
            grades[tasks[run]].append(run.result())
    for rows in grades.values():
        rows.sort(key=lambda r:(r["day"],r["landsat"],r["sentinel"]))
    candidates = {a:geometry.stratify(rows) for a,rows in grades.items()}
    write_json(OUT, {"scope": "unaltered geographic candidates; catalogue and actual view-angle windows only, no scored optical values",
                     "centers": AREAS, "years": YEARS, "qualified_without_pan_pixels": candidates,
                     "hls_sources": {p.relative_to(ROOT).as_posix(): checksum(p) for _,(_,p) in catalogue},
                     "entry_count": {a:len(v) for a,v in candidates.items()}, "checks": grades})
    print("angle-qualified dates", {a:len(v) for a,v in candidates.items()}, flush=True)


if __name__ == "__main__":
    run()
