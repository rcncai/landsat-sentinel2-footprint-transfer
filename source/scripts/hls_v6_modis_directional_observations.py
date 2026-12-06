"""Read small native MODIS directional reflectance and matched daily NBAR windows."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import rasterio
import requests
from shapely.geometry import Point, shape

import hls_v6_landsat8_c1_prospective_trial as trial
from hls_v5_products import checksum, crop
from hls_v6_atmosphere import BRDF, kernels
from hls_v6_inputs import R6, ROOT, STAC, write_json
from hls_v6_pareto_case import asset
from scientific_replay import verify_source


DATA = R6 / "independent_modis_nir_directions"
BASE = trial.inputs.BASE
PLAN = BASE / "MODIS_BRDF_DIRECTIONAL_PILOT.json"
DIRECTIONAL = BASE / "MODIS_DIRECTIONAL_NATIVE_WINDOWS.json"
NBAR = BASE / "MODIS_EXACT_ACQUISITION_DAY_NBAR_WINDOWS.json"
A1 = "modis-09A1-061"
A4 = "modis-43A4-061"
ANGLE = ("sur_refl_szen", "sur_refl_vzen", "sur_refl_raz")
BANDS = ("sur_refl_b02", *ANGLE, "sur_refl_day_of_year", "sur_refl_state_500m", "sur_refl_qc_500m")
NADIR = ("Nadir_Reflectance_Band2", "BRDF_Albedo_Band_Mandatory_Quality_Band2")
WINDOW = 16
INTERVAL = 80
PUBLICATION_WINDOW = 8


def date_key(item):
    date_code = item["id"].split(".")[1]
    start = date(int(date_code[1:5]), 1, 1) + timedelta(days=int(date_code[5:]) - 1)
    annotated = item["properties"].get("datetime") or item["properties"].get("start_datetime")
    if annotated and date.fromisoformat(annotated[:10]) != start:
        raise ValueError("The versioned MODIS granule and start-of-period dates differ")
    return start


def hls_relative_angular_contrast(case):
    flag = asset(case["layers"], "s", "Fmask")[0]
    solid = np.isfinite(flag) & ((np.nan_to_num(flag, nan=255.).astype(np.uint16) & 63) == 0)
    c0, c1, c2 = BRDF["B8A"]
    reflectors = []
    for side in ("s", "l"):
        sza, vza, saa, vaa = (asset(case["layers"], side, b)[0] * .01 for b in ("SZA", "VZA", "SAA", "VAA"))
        good = np.isfinite(sza + vza + saa + vaa) & (sza >= 0.) & (sza < 75.) & (vza >= 0.) & (vza < 20.)
        geometry, volume = kernels(sza[good], vza[good], saa[good] - vaa[good])
        field = np.full(flag.shape, np.nan)
        field[good] = c0 + c1 * geometry + c2 * volume
        reflectors.append(field)
    s, l = reflectors
    use = solid & np.isfinite(s + l) & (s > 0.) & (l > 0.)
    if use.sum() < 100:
        return None
    return float(np.median(abs(l[use] / s[use] - 1.)))


def declare():
    if PLAN.exists():
        return trial.inputs.read(PLAN)
    inputs = trial.inputs.read(trial.inputs.INPUTS)["dates"]
    score = trial.inputs.read(trial.OUT)
    verify_source(trial.inputs.PLAN, score["freeze_sha256"])
    fixed = {r["area"] for r in score["dates"]}
    inventory = []
    for case in inputs:
        angle = hls_relative_angular_contrast(case)
        if angle is not None:
            inventory.append({"area": case["area"], "hls_day": case["day"], "center": case["center_lon_lat"],
                              "absolute_hls_fixed_brdf_ratio_departure": angle})
    selected = [max((r for r in inventory if r["area"] == a), key=lambda r: r["absolute_hls_fixed_brdf_ratio_departure"])
                for a in sorted(fixed)]
    plan = {"scope": "already opened data, selection by HLS source angles without consulting product errors",
            "target_score_sha256": checksum(trial.OUT), "hls_asset_inventory_sha256": checksum(trial.inputs.INPUTS),
            "modis_latest_actual_granule_day_before_hls_days": PUBLICATION_WINDOW,
            "lookback_days": INTERVAL, "native_patch_side_pixels": WINDOW, "candidate_angles": inventory, "selected": selected}
    write_json(PLAN, plan)
    print("Declared", selected, flush=True)
    return plan


def inventory(collection, where, left, right):
    longitude, latitude = where
    params = {"collections": collection, "bbox": f"{longitude-.003},{latitude-.003},{longitude+.003},{latitude+.003}",
              "datetime": f"{left}T00:00:00Z/{right}T23:59:59Z", "limit": 100}
    with requests.get(STAC, params=params, timeout=(8, 24)) as response:
        response.raise_for_status()
        answer = response.json()
    if any(link.get("rel") == "next" for link in answer.get("links", ())):
        raise ValueError("The narrow date range unexpectedly requires STAC pagination")
    items = [r for r in answer["features"] if shape(r["geometry"]).covers(Point(where))]
    if not items:
        raise ValueError(f"The official catalogue contained no centred {collection} observations")
    tiles = {r["id"].split(".")[2] for r in items}
    if len(tiles) != 1:
        raise ValueError("The pilot needs one unique MODIS sinusoidal tile")
    return sorted(items, key=lambda r: (date_key(r), r["id"]))


def blob(specification):
    uri = urlsplit(specification["href"])
    return uri.netloc.split(".")[0], uri.path.split("/")[1]


def retrieve(region, item_bands, stage):
    token_keys = {blob(item["assets"][key]) for item, names in item_bands for key in names}
    signed = {}
    for store, container in sorted(token_keys):
        with requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{store}/{container}", timeout=(8, 15)) as response:
            response.raise_for_status()
            signed[store, container] = response.json()["token"]
    folder = DATA / stage / region["area"]
    folder.mkdir(parents=True, exist_ok=True)

    def read(item, band):
        report = crop(region["area"], item["id"].split(".")[1], item["id"].split(".")[0], band,
                      item, signed, center=region["center"], path_root=ROOT, window_size=WINDOW, destination=folder)
        return report | {"source_band_metadata": item["assets"][band].get("raster:bands", ())}

    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        calls = [(item, [pool.submit(read, item, band) for band in bands]) for item, bands in item_bands]
        for item, jobs in calls:
            sources = [job.result() for job in jobs]
            record = folder / (item["id"] + ".json")
            write_json(record, item)
            rows.append({"area": region["area"], "hls_day": region["hls_day"], "center": region["center"],
                         "day": date_key(item).isoformat(), "platform": item["properties"].get("platform", "terra-aqua"),
                         "item": item["id"], "catalogue_path": record.relative_to(ROOT).as_posix(), "catalogue_sha256": checksum(record),
                         "layers": sources})
            print(region["area"], stage, item["id"], sum(a["status"] == "ok" for a in sources), len(sources), flush=True)
    return rows


def rasters(record):
    verify_source(ROOT / record["catalogue_path"], record["catalogue_sha256"])
    observations = {}
    frame = None
    for layer in record["layers"]:
        if layer["status"] != "ok":
            return None, None
        path = ROOT / layer["path"]
        verify_source(path, layer["sha256"])
        with rasterio.open(path) as raster:
            grid = raster.shape, raster.transform, raster.crs
            if frame is not None and grid != frame:
                raise ValueError("Contemporaneous MODIS layers use different native cell support")
            frame = grid
            observations[layer["band"]] = raster.read(1)
    return observations, frame


def valid_dates(record, fields):
    flags = fields["sur_refl_state_500m"].astype(np.uint16)
    qc = fields["sur_refl_qc_500m"].astype(np.uint32)
    bad = (1 << 2) | (3 << 8) | (1 << 10) | (1 << 12) | (1 << 13) | (1 << 15)
    good = ((flags & 3) == 0) & (((flags >> 3) & 7) == 1) & (((flags >> 6) & 3) < 3) & ((flags & bad) == 0)
    good &= (((qc >> 6) & 15) == 0) & ((qc & 3) == 0)
    b2 = fields["sur_refl_b02"]
    good &= (b2 > 300) & (b2 < 10000) & (fields[ANGLE[0]] > 0) & (fields[ANGLE[0]] < 7500) & (fields[ANGLE[1]] <= 6500)
    acquisition = np.full(flags.shape, -1, dtype=np.int32)
    beginning = date.fromisoformat(record["day"])
    latest = date.fromisoformat(record["hls_day"]) - timedelta(days=PUBLICATION_WINDOW)
    for idx in range(8):
        candidate = beginning + timedelta(days=idx)
        if candidate <= latest and candidate.year == beginning.year:
            matched = np.asarray(fields["sur_refl_day_of_year"]) == candidate.timetuple().tm_yday
            acquisition[good & matched] = candidate.toordinal()
    return acquisition


def collect(kind):
    plan = declare()
    verify_source(trial.OUT, plan["target_score_sha256"])
    records, expected = [], {}
    for where in plan["selected"]:
        t = date.fromisoformat(where["hls_day"])
        first, last = t - timedelta(days=INTERVAL), t - timedelta(days=PUBLICATION_WINDOW)
        if kind == "directional":
            items = inventory(A1, where["center"], first, last)
            records += retrieve(where, [(item, BANDS) for item in items], kind)
        else:
            directional = trial.inputs.read(DIRECTIONAL)
            verify_source(PLAN, directional["plan_sha256"])
            used = Counter()
            for row in directional["records"]:
                if row["area"] == where["area"]:
                    fields, _ = rasters(row)
                    if fields is not None:
                        days = valid_dates(row, fields)
                        used.update(date.fromordinal(int(d)) for d in days.ravel() if d > 0)
            if not used:
                continue
            available = inventory(A4, where["center"], min(used), max(used))
            indexed = {date_key(item): item for item in available}
            expected[where["area"]] = {day.isoformat(): n for day, n in sorted(used.items())}
            records += retrieve(where, [(indexed[day], NADIR) for day in sorted(used) if day in indexed], kind)
    target = DIRECTIONAL if kind == "directional" else NBAR
    write_json(target, {"plan_sha256": checksum(PLAN), "collection": A1 if kind == "directional" else A4,
                        "exact_days_and_valid_directional_samples": expected, "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("directional", "nbar"))
    collect(parser.parse_args().source)
