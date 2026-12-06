"""Screen fresh HLS areas using only instrument angles and scene metadata."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from urllib.parse import urlsplit
import json

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.windows import Window

from hls_v5_products import checksum, credentials
from hls_v6_inputs import R6, RESULTS, ROOT, available_pairs, get_catalogue, timestamp_id, write_json


FRESH_AREAS = {
    "planaltina": (-47.65, -15.58),
    "dookie": (145.704, -36.384),
    "valladolid": (-4.838, 41.701),
}
ARCHIVE = ("2022-01-01", "2025-12-31")
SUMMARY = RESULTS / "NATIVE_EXTERNAL_FRESH_GEOMETRY_SCREEN.json"
MAX_DATES = 20


def angular_window(item, band, location, authorization):
    href = item["assets"][band]["href"]
    url = urlsplit(href)
    token = authorization[url.netloc.split(".")[0], url.path.split("/")[1]]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="22",
                      GDAL_HTTP_CONNECTTIMEOUT="8", GDAL_HTTP_MAX_RETRY="1"):
        with rasterio.open(f"{href}?{token}") as src:
            x, y = Transformer.from_crs(4326, src.crs, always_xy=True).transform(*location)
            for fix in (0, 10_000_000, -10_000_000):
                row, col = src.index(x, y + fix)
                if 80 <= row <= src.height - 80 and 80 <= col <= src.width - 80:
                    window = Window(col - 80, row - 80, 160, 160)
                    raw = src.read(1, window=window)[8::16, 8::16]
                    degrees = np.where(raw != src.nodata, raw * .01, np.nan)
                    return degrees, {"path": href, "same_utm_northing_metres": fix,
                                     "window_column_row": [int(col - 80), int(row - 80)],
                                     "sample_values_native_counts": raw.astype(int).ravel().tolist()}
            raise ValueError("The fixed geographic window lies outside the valid angle tile grid")


def precheck(key, area, pairs, token):
    day, gap, l, s = pairs
    row = {"area": area, "day": day, "nominated_gap_minutes": gap, "landsat": l["id"],
           "sentinel": s["id"], "landsat_platform": l["properties"]["platform"],
           "sentinel_platform": s["properties"]["platform"], "rank": list(key),
           "true_granule_gap_minutes": abs((timestamp_id(l)-timestamp_id(s)).total_seconds())/60,
           "original_catalog_cloud_cover": [l["properties"]["eo:cloud_cover"], s["properties"]["eo:cloud_cover"]]}
    try:
        angles = {(side, band): angular_window(item, band, FRESH_AREAS[area], token)
                  for side, item in (("l", l), ("s", s)) for band in ("VZA", "SZA")}
        vl, vs = angles["l", "VZA"][0], angles["s", "VZA"][0]
        sl, ss = angles["l", "SZA"][0], angles["s", "SZA"][0]
        valid = (vl <= 12) & (vs <= 12) & (abs(vl-vs) <= 6) & (abs(sl-ss) <= 6)
        return row | {"status": "checked", "eligible_fraction": float(valid.mean()),
                      "angles": {f"{s}{b}": v[1] for (s, b), v in angles.items()}}
    except (OSError, ValueError, rasterio.errors.RasterioError) as e:
        return row | {"status": type(e).__name__, "eligible_fraction": 0.}


def stratify(cases):
    ranked = sorted((r for r in cases if r["eligible_fraction"] >= .50), key=lambda r: r["rank"])
    seen_quarters, selected = set(), []
    for first in (True, False):
        for r in ranked:
            d = date.fromisoformat(r["day"])
            quarter = d.year, (d.month-1)//3
            if len(selected) >= MAX_DATES or (first and quarter in seen_quarters):
                continue
            if any(abs((d-date.fromisoformat(z["day"])).days) < 7 for z in selected):
                continue
            selected.append({k: v for k, v in r.items() if k not in {"rank", "angles"}})
            seen_quarters.add(quarter)
    return sorted(selected, key=lambda r: r["day"])


def census(area, location):
    path = R6 / f"stac_external_screen_2_{area}.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    try:
        return get_catalogue(area, region=(location, ARCHIVE), branch="external_screen_2")
    except RuntimeError as e:
        if "pagination exceeded" not in str(e):
            raise
    parts = [get_catalogue(area, region=(location, (f"{year}-01-01", f"{year+1}-12-31")),
                           branch=f"external_screen_2_{year}") for year in (2022, 2024)]
    records = {r["id"]: r for p in parts for r in p["records"]}
    merged = {"area": area, "query_parts": [p["query"] for p in parts],
              "pages": [page for p in parts for page in p["pages"]], "records": list(records.values())}
    write_json(path, merged)
    return merged


def run():
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {a: pool.submit(census, a, loc) for a, loc in FRESH_AREAS.items()}
        catalogues = {a: job.result() for a, job in jobs.items()}
    metadata = {a: list(available_pairs(c, a, location=FRESH_AREAS[a]).values()) for a, c in catalogues.items()}
    print("metadata-qualified dates", {a: len(rows) for a, rows in metadata.items()}, flush=True)
    token = credentials([v[1] for rows in metadata.values() for v in rows])
    grouped = {a: [] for a in FRESH_AREAS}
    with ThreadPoolExecutor(max_workers=11) as pool:
        tasks = [pool.submit(precheck, rank, area, item, token) for area, rows in metadata.items()
                 for rank, item in rows]
        for pending in as_completed(tasks):
            row = pending.result()
            grouped[row["area"]].append(row)
    source = [R6 / f"stac_external_screen_2_{a}.json" for a in FRESH_AREAS]
    write_json(SUMMARY, {"inputs_before_method_freeze": "only scene metadata, VZA and SZA; no reflectance or NDVI",
                         "coordinates": FRESH_AREAS, "minimum_angle_coverage_for_scene": .50,
                         "source_metadata_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in source},
                         "angle_receipts": {a: sorted(values, key=lambda r: r["day"]) for a, values in grouped.items()},
                         "selected": {a: stratify(r) for a, r in grouped.items()}})
    print("eligible separated dates", {a: len(stratify(rows)) for a, rows in grouped.items()}, flush=True)


if __name__ == "__main__":
    run()
