"""Acquire bounded native HLS windows and score the frozen red-band intervention."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.windows import Window
import requests
from shapely.geometry import Point, shape

from hls_v5_bandpass import RAW, RESULT, SHIFTS, ndvi, responses
from hls_v5_observable_test import closest_published, extra_bands, moment


AREAS = {
    "julich": (6.41, 50.91),
    "waikato": (175.32, -37.86),
    "lamto": (-5.02, 6.23),
    "lamto_extended": (-5.02, 6.23),
    "kiboko": (37.719, -2.215),
    "planaltina": (-47.65, -15.58),
}
TROPICAL = ("lamto", "lamto_extended", "kiboko", "planaltina")
GREEN_SHIFT = {"Sentinel-2A": (1.0053, -.0009), "Sentinel-2B": (1.0075, -.0008)}
SATELLITES = {"sentinel-2a": "Sentinel-2A", "sentinel-2b": "Sentinel-2B"}
LAYERS = {"l": ("B04", "B05", "Fmask", "SZA", "VZA"), "s": ("B03", "B04", "B8A", "Fmask", "SZA", "VZA")}
PATCH = RAW / "native_hls_windows"
SIDE = 160
TERMS = ("hls", "unadjusted", "published_form", "two_band")


def checksum(path):
    with path.open("rb") as inp:
        return file_digest(inp, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def catalogue(area):
    return json.loads((RAW / f"stac_catalog_{area}.json").read_bytes())


def matching(area):
    point = Point(*AREAS[area])
    def acceptable(item):
        return item["id"].endswith(".v2.0") and item["properties"]["eo:cloud_cover"] <= 65 and shape(item["geometry"]).covers(point)
    items = [item for item in catalogue(area)["records"] if acceptable(item)]
    landsat = [item for item in items if item["collection"] == "hls2-l30"]
    sentinel = [item for item in items if item["collection"] == "hls2-s30" and item["properties"]["platform"] in SATELLITES]
    grouped = {}
    for l in landsat:
        p = l["properties"]
        t = pd.Timestamp(p["datetime"])
        for s in sentinel:
            v = s["properties"]
            dt = abs((pd.Timestamp(v["datetime"]) - t).total_seconds()) / 60
            if l["id"].split(".")[2] == s["id"].split(".")[2] and dt <= 45:
                key = (p["eo:cloud_cover"] + v["eo:cloud_cover"], dt, l["id"], s["id"])
                day = t.date().isoformat()
                saved = grouped.get(day)
                if saved is None or key < saved[0]:
                    grouped[day] = key, l, s
    return [(day, key[1], l, s) for day, (key, l, s) in sorted(grouped.items())]


def plan(stage):
    if stage == "development":
        return {"julich": matching("julich")}, {}
    inventory = {area: matching(area) for area in TROPICAL}
    selected = next((area for area, pairs in inventory.items() if len(pairs) >= 3), None)
    available = {"waikato": matching("waikato")}
    if selected is not None:
        available[selected] = inventory[selected]
    return available, {key: len(value) for key, value in inventory.items()}


def layer_path(area, day, side, band):
    return PATCH / f"{area}_{day}_{side}_{band}.tif"


def credentials(pairs):
    specs = {}
    for _, _, l, s in pairs:
        for side, item in (("l", l), ("s", s)):
            for band in LAYERS[side]:
                href = item["assets"][band]["href"]
                url = urlsplit(href)
                key = url.netloc.split(".")[0], url.path.split("/")[1]
                if key not in specs:
                    with requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{key[0]}/{key[1]}",
                                      timeout=(8, 15)) as reply:
                        reply.raise_for_status()
                        specs[key] = reply.json()["token"]
    return specs


def crop(area, day, side, name, item, tokens, *, destination=PATCH, center=None, path_root=RAW, window_size=SIDE):
    path = destination / f"{area}_{day}_{side}_{name}.tif"
    href = item["assets"][name]["href"]
    root = urlsplit(href)
    token = tokens[root.netloc.split(".")[0], root.path.split("/")[1]]
    try:
        if not path.is_file():
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="18",
                              GDAL_HTTP_CONNECTTIMEOUT="8", GDAL_HTTP_MAX_RETRY="1",
                              GDAL_HTTP_RETRY_DELAY="1", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
                with rasterio.open(f"{href}?{token}") as ip:
                    location = AREAS[area] if center is None else center
                    current_x, current_y = Transformer.from_crs(4326, ip.crs, always_xy=True).transform(*location)
                    row, col = ip.index(current_x, current_y)
                    window = Window(col-window_size//2, row-window_size//2, window_size, window_size)
                    if window.col_off < 0 or window.row_off < 0 or window.col_off + window_size > ip.width or window.row_off + window_size > ip.height:
                        raise ValueError("Fixed window extends beyond the native tile")
                    payload = ip.read(1, window=window)
                    profile = {"driver": "GTiff", "count": 1, "height": window_size, "width": window_size,
                               "crs": ip.crs, "transform": ip.window_transform(window),
                               "dtype": payload.dtype, "nodata": ip.nodata, "compress": "deflate"}
                    temporary = path.with_suffix(".part.tif")
                    with rasterio.open(temporary, "w", **profile) as out:
                        out.write(payload, 1)
                    temporary.replace(path)
        return {"side": side, "band": name, "source": href, "status": "ok",
                "path": path.relative_to(path_root).as_posix(), "bytes": path.stat().st_size, "sha256": checksum(path)}
    except (OSError, ValueError, rasterio.errors.RasterioError) as failure:
        # Raster errors may echo a temporary access query. Report only the exception class.
        return {"side": side, "band": name, "source": href, "status": "unavailable", "error": type(failure).__name__}


def collect(stage):
    areas, excluded = plan(stage)
    PATCH.mkdir(parents=True, exist_ok=True)
    items = [pair for region in areas.values() for pair in region]
    if not items:
        raise ValueError(f"No fixed metadata pairs for {stage}")
    tokens = credentials(items)
    rows = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        work = []
        for area, pairs in areas.items():
            for day, minutes, l, s in pairs:
                jobs = [pool.submit(crop, area, day, side, band, source, tokens)
                        for side, source in (("l", l), ("s", s)) for band in LAYERS[side]]
                work.append((area, day, minutes, l, s, jobs))
        for area, day, minutes, l, s, jobs in work:
            sources = [job.result() for job in jobs]
            record = {"area": area, "day": day, "minutes": minutes, "landsat": l["id"], "sentinel": s["id"],
                      "landsat_platform": l["properties"]["platform"], "sentinel_platform": s["properties"]["platform"],
                      "layers": sources}
            rows.append(record)
            print(area, day, len([source for source in sources if source["status"] == "ok"]), "/", len(sources), flush=True)
    manifest = {"stage": stage, "protocol_sha256": checksum(RESULT / "PRODUCT_PROTOCOL.md"),
                "tropical_catalogue_eligible_dates": excluded, "pairs": rows}
    write_json(RESULT / f"{stage}_native_product_manifest.json", manifest)


def product_arrays(pair):
    reference_grid = None
    arrays = {}
    for layer in pair["layers"]:
        path = RAW / layer["path"]
        with rasterio.open(path) as raster:
            grid = raster.crs, raster.transform, raster.shape
            if reference_grid is not None and grid != reference_grid:
                raise ValueError(f"HLS source grids differ at {pair['area']} on {pair['day']}")
            reference_grid = grid
            values = raster.read(1)
            band = layer["band"]
            if band.startswith("B"):
                values = np.where(values == raster.nodata, np.nan, values * .0001)
            elif band in ("SZA", "VZA"):
                values = np.where(values == raster.nodata, np.nan, values * .01)
            arrays[layer["side"], band] = values
    return arrays, reference_grid


def red_projection(sensor, spectrometers):
    red = spectrometers[sensor][0]
    green, _ = extra_bands(sensor)
    oli = spectrometers["Landsat-8"][0]
    return np.linalg.solve(np.asarray([moment(x, 1) for x in (green, red)]).T, moment(oli, 1))


def scene(pair, training, instrument):
    row = {key: value for key, value in pair.items() if key != "layers"}
    if any(layer["status"] != "ok" for layer in pair["layers"]):
        return {**row, "status": "missing_cog_window"}, None
    v, grid = product_arrays(pair)
    red, nir, green = (v["s", name] for name in ("B04", "B8A", "B03"))
    target_red, target_nir = (v["l", name] for name in ("B04", "B05"))
    native = ndvi(red, nir)
    truth = ndvi(target_red, target_nir)
    vm, sm = v["l", "Fmask"], v["s", "Fmask"]
    clean = ((vm & 63) == 0) & ((sm & 63) == 0) & ((vm >> 6) <= 2) & ((sm >> 6) <= 2)
    angle = ((v["s", "VZA"] <= 12) & (v["l", "VZA"] <= 12) &
             (np.abs(v["s", "VZA"]-v["l", "VZA"]) <= 6) & (np.abs(v["s", "SZA"]-v["l", "SZA"]) <= 6))
    validity = np.logical_and.reduce([(np.isfinite(x) & (x > 0) & (x <= 1))
                                      for x in (red, nir, green, target_red, target_nir)])
    support = clean & angle & validity & (native >= .45) & (native <= .90)
    if support.sum() < 100:
        return {**row, "status": "insufficient_common_native_pixels", "common_pixels": int(support.sum()),
                "qa_pixels": int(clean.sum()), "qa_and_angle_pixels": int((clean & angle).sum())}, None
    sensor = SATELLITES[pair["sentinel_platform"]]
    (r_a, r_b), (n_a, n_b) = SHIFTS[sensor]
    g_a, g_b = GREEN_SHIFT[sensor]
    raw_red, raw_nir, raw_green = (red-r_b)/r_a, (nir-n_b)/n_a, (green-g_b)/g_a
    weights = red_projection(sensor, instrument)
    changed_red = weights[0]*raw_green + weights[1]*raw_red
    changed_ndvi = ndvi(changed_red, nir)
    n = pd.DataFrame({"msi_red": raw_red[support], "msi_nir": raw_nir[support], "hls_nir": nir[support],
                      "msi_ndvi": ndvi(raw_red[support], raw_nir[support])})
    published, _, _, _ = closest_published(training[training.sensor.eq(sensor)], n)
    compared = np.full(native.shape, np.nan)
    compared[support] = published
    preds = {"hls": native, "unadjusted": ndvi(raw_red, raw_nir), "published_form": compared, "two_band": changed_ndvi}
    errors = {name: float(np.mean(np.abs(values[support]-truth[support]))) for name, values in preds.items()}
    biases = {name: float(np.mean(values[support]-truth[support])) for name, values in preds.items()}
    strict = support & ((vm >> 6) <= 1) & ((sm >> 6) <= 1)
    strict_errors = ({name: float(np.mean(np.abs(values[strict]-truth[strict]))) for name, values in preds.items()}
                     if strict.sum() >= 100 else {})
    area_error = {name: float((np.count_nonzero(values[support] >= .6)-np.count_nonzero(truth[support] >= .6))*.09)
                  for name, values in preds.items()}
    red_mae = [float(np.mean(np.abs(x[support]-target_red[support]))) for x in (red, changed_red)]
    image = {"scene": row, "grid": grid, "support": support, "hls": native, "reference": truth, "two_band": changed_ndvi}
    return {**row, "status": "scored", "common_pixels": int(support.sum()), "ndvi_mae": errors, "ndvi_bias": biases,
            "low_aerosol_pixels": int(strict.sum()), "low_aerosol_ndvi_mae": strict_errors,
            "ndvi_0_6_area_error_ha": area_error, "hls_red_mae": red_mae[0], "two_band_red_mae": red_mae[1]}, image


def plot(image):
    from matplotlib import pyplot as plt
    info, keep = image["scene"], image["support"]
    channels = [image["hls"], image["two_band"], image["reference"],
                abs(image["two_band"]-image["reference"])-abs(image["hls"]-image["reference"])]
    names = ["Published S30 NDVI", "Two-band correction", "L30 reference", "Change in absolute error"]
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.35), layout="constrained")
    for index, (axis, values, title) in enumerate(zip(axes, channels, names)):
        shown = np.where(keep, values, np.nan)
        scale = (.45, .9) if index < 3 else (-.025, .025)
        view = axis.imshow(shown, cmap="YlGn" if index < 3 else "RdBu_r", vmin=scale[0], vmax=scale[1],
                           extent=(0, 4.8, 0, 4.8), interpolation="nearest")
        axis.set_title(title, loc="left", fontsize=9)
        axis.set_xticks([0, 2.4, 4.8])
        axis.set_xlabel("km", labelpad=1)
        axis.set_yticks([0, 2.4, 4.8] if index == 0 else [])
        if index in (2, 3):
            fig.colorbar(view, ax=axis, orientation="horizontal", shrink=.9, pad=.07)
    fig.suptitle(f"{info['area']}  |  {info['day']}  |  Native 30 m common support", fontsize=11)
    figures = RESULT / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / f"{info['area']}_{info['day']}_ndvi_products.png", dpi=165)
    plt.close(fig)


def score(stage):
    manifest = json.loads((RESULT / f"{stage}_native_product_manifest.json").read_bytes())
    training = pd.read_csv(RESULT / "grassland_paired_spectra.csv")
    instrument = responses()
    rows, figures = [], {}
    for pair in manifest["pairs"]:
        record, image = scene(pair, training, instrument)
        rows.append(record)
        if image is not None and pair["area"] not in figures:
            figures[pair["area"]] = image
    for figure in figures.values():
        plot(figure)
    regions = {}
    for area in sorted({row["area"] for row in rows}):
        origin = [row for row in rows if row["area"] == area]
        valid = [row for row in origin if row["status"] == "scored"]
        entry = {"metadata_pairs": len(origin), "scored_dates": len(valid)}
        if valid:
            for name in ("ndvi_mae", "ndvi_bias", "ndvi_0_6_area_error_ha"):
                entry[name] = {term: float(np.mean([row[name][term] for row in valid])) for term in TERMS}
            entry["hls_red_mae"] = float(np.mean([row["hls_red_mae"] for row in valid]))
            entry["two_band_red_mae"] = float(np.mean([row["two_band_red_mae"] for row in valid]))
            strict = [row for row in valid if row["low_aerosol_ndvi_mae"]]
            if strict:
                entry["low_aerosol_ndvi_mae"] = {term: float(np.mean([row["low_aerosol_ndvi_mae"][term] for row in strict]))
                                                 for term in TERMS}
        regions[area] = entry
    write_json(RESULT / f"{stage}_native_product_results.json", {"regions": regions, "pairs": rows})
    print(json.dumps(regions, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "collect", "score"))
    parser.add_argument("stage", choices=("development", "holdout"))
    args = parser.parse_args()
    if args.operation == "plan":
        subset, other = plan(args.stage)
        print(json.dumps({"selected": {key: [(a, b, c["id"], d["id"]) for a,b,c,d in rows]
                                        for key, rows in subset.items()}, "tropical_catalogue": other}, indent=2))
    elif args.operation == "collect":
        collect(args.stage)
    else:
        score(args.stage)


if __name__ == "__main__":
    main()
