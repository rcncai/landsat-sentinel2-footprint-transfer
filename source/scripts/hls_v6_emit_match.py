"""Compare true EMIT spectra and Landsat on a common approximately 60 m footprint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import h5py
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, Polygon, box, shape

from hls_v5_bandpass import RAW, RESPONSE_FILES, convolution, ndvi
from hls_v5_products import credentials, crop
from hls_v6_emit_inputs import PATCHES
from hls_v6_inputs import R6, RESULTS, ROOT, WINDOWS, write_json
from hls_v6_multiband import read_native
from scientific_replay import verify_source


KEY = "barataria"
CODE = {"l": ("B01", "B02", "B03", "B04", "B05", "Fmask", "SZA", "VZA"),
        "s": ("B01", "B02", "B03", "B04", "B8A", "Fmask", "SZA", "VZA")}
COEFFICIENT_BANDS = {"l": ("B01", "B02", "B03", "B04", "B05"), "s": ("B01", "B02", "B03", "B04", "B8A")}


def time(value):
    return pd.Timestamp(value).to_pydatetime()


def collect():
    catalogue = json.loads((R6 / "emit_barataria_hls_catalog.json").read_bytes())
    em = json.loads((R6 / "emit_barataria_receipt.json").read_bytes())
    axes = em["geospatial_and_date_attributes"]
    midpoint = time(axes["time_coverage_start"]) + (time(axes["time_coverage_end"])-time(axes["time_coverage_start"]))/2
    source = [x for x in catalogue["features"] if shape(x["geometry"]).covers(Point(PATCHES[KEY]))]
    def rank(row):
        props = row["properties"]
        return abs((time(props["datetime"])-midpoint).total_seconds()), props["eo:cloud_cover"], row["id"]
    l = min((x for x in source if x["collection"]=="hls2-l30"), key=rank)
    # Prefer the same grid for the later contextual S30 scene.
    tile = l["id"].split(".")[2]
    s = min((x for x in source if x["collection"]=="hls2-s30" and x["id"].split(".")[2]==tile), key=rank)
    # On this boundary the two L30 copies have identical acquisition. Use the less cloudy Sentinel tile.
    companions = [(l_item, s_item) for l_item in source if l_item["collection"]=="hls2-l30" and rank(l_item)[0]==rank(l)[0]
                  for s_item in source if s_item["collection"]=="hls2-s30" and l_item["id"].split(".")[2]==s_item["id"].split(".")[2]]
    l, s = min(companions, key=lambda x: rank(x[1]))
    tokens = credentials([("2024-04-04", 0, l, s)])
    WINDOWS.mkdir(exist_ok=True)
    cases = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for side, item in (("l", l), ("s", s)):
            utc = time(item["properties"]["datetime"])
            day = utc.date().isoformat()
            layer = [pool.submit(crop, KEY, day, side, code, item, tokens, destination=WINDOWS,
                                 center=PATCHES[KEY], path_root=ROOT) for code in CODE[side]]
            pixels = [job.result() for job in layer]
            cases.append({"side": side, "product": item["id"], "platform": item["properties"]["platform"],
                          "day": day, "time_offset_minutes": (utc-midpoint).total_seconds()/60, "layers": pixels})
            print(side, day, sum(x["status"]=="ok" for x in pixels), "/", len(pixels), flush=True)
    write_json(RESULTS / "emit_native_hls_match_receipts.json", {"center": PATCHES[KEY], "emit_patch": em["patch"],
               "emit_midpoint": midpoint.isoformat(), "cases": cases})


def hls_footprint(data, cell, transform, side):
    inv = ~transform
    x, y, r, t = cell.bounds
    min_col, max_row = inv*(x, y)
    max_col, min_row = inv*(r, t)
    acc, total = [], 0.
    shape = data[side, "Fmask"].shape
    offs = COEFFICIENT_BANDS[side]
    for iy in range(max(0, int(np.floor(min_row))), min(shape[0], int(np.ceil(max_row)))):
        for ix in range(max(0, int(np.floor(min_col))), min(shape[1], int(np.ceil(max_col)))):
            x0, y1 = transform*(ix, iy)
            x1, y0 = transform*(ix+1, iy+1)
            weight = cell.intersection(box(x0, y0, x1, y1)).area
            bits = int(data[side, "Fmask"][iy, ix])
            if weight == 0 or (bits & 63) or (bits >> 6) > 2:
                continue
            level = [data[side, band][iy, ix] for band in offs]
            if not np.isfinite(level).all():
                continue
            acc.append(np.asarray(level)*weight)
            total += weight
    if total < .95*cell.area:
        return None
    return np.sum(acc, axis=0)/total


def score():
    receipt = json.loads((RESULTS / "emit_native_hls_match_receipts.json").read_bytes())
    raw_receipt = receipt["emit_patch"]
    data_path = R6 / raw_receipt["local_path"]
    verify_source(data_path, raw_receipt["local_sha256"])
    with np.load(data_path, allow_pickle=False) as file:
        good = file["good_wavelength"] > 0
        wave = file["wavelength"][good]
        shape = file["native_lat"].shape
        cube = file["reflectance"].reshape(-1, len(good))[:, good]
        la, lo = file["native_lat"], file["native_lon"]
    maps, grids = {}, {}
    rows = []
    for a in receipt["cases"]:
        side = a["side"]
        arrays, grid, missing = read_native(a)
        if missing:
            raise ValueError(f"Incomplete EMIT comparison case {a['product']}")
        maps[side] = arrays
        grids[side] = grid
    assert grids["l"] == grids["s"]
    _, tr, crs = grids["l"]
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    X, Y = to_grid.transform(lo, la)
    with h5py.File(RAW / RESPONSE_FILES["Landsat-8"][0]) as h:
        rsr = {band: (value["wavelength"][:]*value["wavelength"].attrs["scale"]*1e9,
                      np.maximum(value["response"][:], 0)) for band, value in h.items() if band in ("B1","B2","B3","B4","B5")}
    measured = np.column_stack([convolution(wave, cube, rsr[f"B{b}"]) for b in range(1, 6)]).reshape(*shape, 5)
    for i in range(1, shape[0]-1):
        for j in range(1, shape[1]-1):
            xp, yp = float(X[i,j]), float(Y[i,j])
            xy = []
            for a, b in ((i-1,j-1),(i-1,j),(i,j),(i,j-1)):
                xy.append((float(X[a:a+2,b:b+2].mean()), float(Y[a:a+2,b:b+2].mean())))
            cell = Polygon(xy)
            if cell.is_empty or not cell.is_valid or not 1500 < cell.area < 8500:
                continue
            raw = measured[i,j]
            if not np.isfinite(raw).all() or not ((raw > 0) & (raw < 1)).all() or not .45 <= ndvi(raw[3], raw[4]) <= .9:
                continue
            native, later = (hls_footprint(maps[side], cell, tr, side) for side in ("l", "s"))
            row = {"row": i, "column": j, "east_m": xp, "north_m": yp, "footprint_m2": float(cell.area)}
            for group, values in (("emit_oli",raw),("simultaneous_l30",native),("later_s30_context_only",later)):
                if values is not None:
                    row |= {group+"_"+band: float(value) for band, value in zip(("coastal","blue","green","red","nir"),values,strict=True)}
                    row[group+"_ndvi"] = float(ndvi(values[3], values[4]))
            rows.append(row)
    frame = pd.DataFrame(rows)
    groups = {}
    for label in ("simultaneous_l30", "later_s30_context_only"):
        keep = frame.dropna(subset=label+"_red")
        bands = {}
        for key in ("coastal", "blue", "green", "red", "nir", "ndvi"):
            d = keep[label+"_"+key]-keep["emit_oli_"+key]
            bands[key] = {"bias": d.mean(), "mae": d.abs().mean()} if len(d) else None
        groups[label] = {"scored_60m_footprints": len(keep), "score": bands}
    write_json(RESULTS / "emit_hls_measured_agreement.json", {"context": "one actual EMIT-L8 same-day measurement; S30 acquired two days later",
               "gaps_minutes": {p["side"]:p["time_offset_minutes"] for p in receipt["cases"]},
               "eligible_emit_60m_pixels": len(rows), "paired_scores": groups})
    frame.to_csv(RESULTS / "emit_hls_measured_footprints.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "score"))
    collect() if parser.parse_args().mode=="collect" else score()
