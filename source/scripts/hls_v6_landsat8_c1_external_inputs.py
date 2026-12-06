"""Resolve the exact prospective Landsat 8 and Sentinel input products."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import rasterio
import requests
from requests import RequestException
from shapely.geometry import Point, shape

import hls_v6_landsat8_c1_aligned_pan as aligned_pan
from hls_v6_area_native_fresh_screen import masked_grid_crop
import hls_v6_landsat8_c1_frozen_sources as source_plan
import hls_v6_landsat8_c1_native_ties_recovery as native_ties
import hls_v6_landsat8_c1_quality_geometry as quality
from hls_v5_products import LAYERS, checksum, credentials, crop
from hls_v6_atmosphere import CODES, find_original, path_for, signed, tile, tokens
from hls_v6_inputs import ADDITIONAL, R6, RESULTS, ROOT, timestamp_id, write_json
from hls_v6_pareto_case import asset
from hls_v6_pan_source_headers import equal_header
from hls_v6_spatial_response import cut_sentinel
from hls_v6_transfer_acquisition_recovery import metadata_offset
from scientific_replay import verify_source


BASE = RESULTS / "landsat8_c1_external"
DATA = R6 / "landsat8_c1_external"
MSI = BASE / "BLIND_NATIVE_MSI_CATALOGUE.json"
MSI_RECOVERED = BASE / "BLIND_NATIVE_MSI_RECOVERY.json"
PLAN = BASE / "PROSPECTIVE_PRODUCT_FREEZE.json"
SCORE_LOCK = BASE / "SCORING_INPUT_LOCK.json"
INPUTS = BASE / "HLS_NATIVE_INPUTS.json"
SWITCH_INPUTS = BASE / "SWITCH_L30_INPUTS.json"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
EARTH_BANDS = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "B8A": "nir08", "AOT": "aot", "SCL": "scl"}


def read(path):
    return json.loads(path.read_bytes())


def by_date(rows):
    return {(r["area"], r["day"]): r for r in rows}


def registration_records():
    source = read(source_plan.PLAN)
    c1 = read(aligned_pan.OUT)
    verify_source(source_plan.PLAN, c1["source_plan_sha256"])
    verify_source(native_ties.OUT, c1["source_alignment_sha256"])
    masks = by_date(read(quality.OUT)["records"])
    exact = by_date(read(native_ties.OUT)["dates"])
    for area, rows in source["sites"].items():
        for row in rows:
            scene = masks[area, row["day"]]
            landsat = exact[area, row["day"]]
            if (scene["landsat"], scene["sentinel"]) != (row["landsat"], row["sentinel"]) or landsat["status"] != "actual_independent_native_blue_green_test":
                raise ValueError("An unexpected acquisition entered the blind optical panel")
            yield {**row, "area": area, "nominated_gap_minutes": scene["nominated_gap_minutes"],
                   "landsat_level1_scene": landsat["level1_id_in_hls_source_header"], "exact_c2_catalogue": landsat["c2_catalogue"]}


def catalogue():
    if MSI.exists():
        raise FileExistsError(MSI)
    plan = read(source_plan.PLAN)
    folder = DATA / "sen2cor"
    folder.mkdir(parents=True, exist_ok=True)
    BASE.mkdir(exist_ok=True)

    def lookup(row):
        status = "no_native_companion_found"
        for _ in range(3):
            try:
                item = find_original(row, directory=folder, center=plan["centers"][row["area"]])
                if item is not None:
                    file = path_for(row, "stac.json", folder)
                    return {"area": row["area"], "day": row["day"], "status": "catalogue_match", "item": item["id"],
                            "catalogue": file.relative_to(ROOT).as_posix(), "sha256": checksum(file)}
                break
            except RequestException as failure:
                status = type(failure).__name__
        return {"area": row["area"], "day": row["day"], "status": status}

    with ThreadPoolExecutor(max_workers=4) as pool:
        status = list(pool.map(lookup, registration_records()))
    counts = {a: sum(r["area"] == a and r["status"] == "catalogue_match" for r in status) for a in plan["sites"]}
    write_json(MSI, {"source_cohort_sha256": checksum(source_plan.PLAN), "target_pixels_opened": 0,
                     "total_native_companions": counts, "dates": status})
    print(counts, [(r["area"], r["day"], r["status"]) for r in status if r["status"] != "catalogue_match"], flush=True)


def hls_catalogues():
    source = read(source_plan.PLAN)
    received = read(source_plan.TIES)["source_catalogue_sha256"]
    result = {}
    for name, digest in received.items():
        verify_source(ROOT / name, digest)
        archive = read(ROOT / name)
        if archive["area"] in source["sites"]:
            result.update({r["id"]: r for r in archive["records"]})
    return result, received


def public_msi_item(row, center, hls):
    date = row["day"]
    lon, lat = center
    parameters = {"collections": "sentinel-2-l2a", "limit": 80, "bbox": f"{lon-.04},{lat-.04},{lon+.04},{lat+.04}",
                  "datetime": f"{date}T00:00:00Z/{date}T23:59:59Z"}
    with requests.get(EARTH_SEARCH, params=parameters, timeout=(10, 24)) as response:
        response.raise_for_status()
        items = response.json()["features"]
    tile = row["sentinel"].split(".")[2][1:]
    take = timestamp_id(hls).strftime("%Y%m%dT%H%M%S")
    actual_time = pd.Timestamp(hls["properties"]["datetime"])

    def matched(item):
        p = item["properties"]
        mgrs = f"{p['mgrs:utm_zone']:02d}{p['mgrs:latitude_band']}{p['mgrs:grid_square']}"
        return (mgrs == tile and p["platform"] == row["sentinel_platform"] and take in p["s2:datatake_id"]
                and abs((pd.Timestamp(p["datetime"]) - actual_time).total_seconds()) < 1.
                and set(EARTH_BANDS.values()) <= item["assets"].keys() and shape(item["geometry"]).covers(Point(*center)))

    candidates = [item for item in items if matched(item)]
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item["properties"]["s2:processing_baseline"], item["id"]))


def authorization_key(uri):
    address = urlsplit(uri)
    return address.netloc.split(".")[0], address.path.split("/")[1]


def earth_quantification(item):
    channels = {k: item["assets"][v]["raster:bands"][0] for k, v in EARTH_BANDS.items() if k.startswith("B")}
    scales = {r["scale"] for r in channels.values()}
    if scales != {.0001} or any(r["offset"] != -.1 or r["nodata"] != 0 for r in channels.values()):
        raise ValueError("The public COG radiometry is not the registered 05.00 Sentinel-2 reflectance convention")
    applied = item["properties"]["earthsearch:boa_offset_applied"]
    if not isinstance(applied, bool):
        raise ValueError("The archived COG requires an explicit offset application flag")
    return {"reflectance": 1. / scales.pop(), "aot": 1. / item["assets"]["aot"]["raster:bands"][0]["scale"],
            "offsets": {code: 0. if applied else r["offset"] / r["scale"] for code, r in channels.items()}}


def green_check(row, center, book, item):
    area, day = row["area"], row["day"]
    land, sentinel = (book[row[key]] for key in ("landsat", "sentinel"))
    retained = DATA / "blind_visible_recovery"
    retained.mkdir(exist_ok=True)
    hls = crop(area, day, "s", "B03", sentinel, credentials([(day, 0, land, sentinel)]),
               center=center, path_root=ROOT, destination=retained)
    values, frame = asset([hls], "s", "B03")
    uri = item["assets"]["green"]["href"]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="20"):
        with rasterio.open(uri) as source:
            if source.res != (10., 10.) or source.dtypes[0] != "uint16" or source.nodata != 0.:
                raise ValueError("The 10 m COG has inconsistent native metadata")
            header = [source.scales[0], source.offsets[0]]
            declared = [item["assets"]["green"]["raster:bands"][0][key] for key in ("scale", "offset")]
            if header not in ([1., 0.], declared):
                raise ValueError("An explicit TIFF radiometry contradicts the source catalogue")
    q = earth_quantification(item)
    public = tile(retained / f"{area}_{day}_green_l2a_effective_boa.tif", uri, "B03", frame, {authorization_key(uri): ""}, q)
    calibrated, matched = asset([public | {"side": "s"}], "s", "B03")
    if matched != frame:
        raise ValueError("The registered visible verification grid changed")
    clear = np.isfinite(values + calibrated) & (values > 0.)
    applied = item["properties"]["earthsearch:boa_offset_applied"]
    errors = [float(np.mean(abs(values[clear] * .0001 - (calibrated[clear] + delta)))) for delta in (0., -.1 if applied else .1)]
    if clear.sum() < 500 or errors[0] >= errors[1]:
        raise ValueError("The prescribed Sentinel-2 BOA offset failed the independent visible check")
    return {"native_10m_tiff_scale_offset": header, "boa_offset_already_applied_by_cog_publisher": applied,
            "used_official_stac_quantification": q, "green_mae_flag_convention_vs_reversed_convention": errors,
            "n_common_non_target_pixels": int(clear.sum()),
            "hls_original_green": hls, "provider_boa_green": public}


def recover_catalogue():
    if MSI_RECOVERED.exists():
        raise FileExistsError(MSI_RECOVERED)
    primary = read(MSI)
    verify_source(source_plan.PLAN, primary["source_cohort_sha256"])
    sites = read(source_plan.PLAN)["centers"]
    selected = by_date(registration_records())
    atlas, _ = hls_catalogues()
    repaired = []
    for initial in primary["dates"]:
        if initial["status"] == "catalogue_match":
            repaired.append(initial | {"provider": "planetary_computer"})
            continue
        a, day = initial["area"], initial["day"]
        row = selected[a, day]
        item = public_msi_item(row, sites[a], atlas[row["sentinel"]])
        if item is None:
            repaired.append(initial)
            continue
        name = DATA / "sen2cor" / f"{a}_{day}_earth_search_native_item.json"
        write_json(name, item)
        checked_green = green_check(row, sites[a], atlas, item)
        repaired.append(initial | {"status": "catalogue_match", "item": item["id"], "provider": "earth_search",
                                   "matched_hls_sentinel": row["sentinel"], "catalogue": name.relative_to(ROOT).as_posix(),
                                   "sha256": checksum(name), "non_target_green_radiometric_check": checked_green})
    counts = {a: sum(r["area"] == a and r["status"] == "catalogue_match" for r in repaired) for a in sites}
    write_json(MSI_RECOVERED, {"source_cohort_sha256": checksum(source_plan.PLAN), "original_metadata_attempt_sha256": checksum(MSI),
                               "n_target_pixels_opened": 0, "native_companions": counts, "dates": repaired})
    print(counts, [(r['area'], r['day'], r['status']) for r in repaired if r['status'] != 'catalogue_match'], flush=True)


def verified_plan():
    locked = read(PLAN)
    for name, digest in locked["files_sha256"].items():
        verify_source(ROOT / name, digest)
    return locked


def native_assets(row, reference, source, original, native_tokens):
    catalogue = ROOT / source["catalogue"]
    verify_source(catalogue, source["sha256"])
    where = DATA / "sen2cor"
    if source["provider"] == "earth_search":
        physics = earth_quantification(original)
        item = original | {"assets": {label: original["assets"][band] for label, band in EARTH_BANDS.items()}}
        access = {authorization_key(v["href"]): "" for v in item["assets"].values()}
        metadata = catalogue
        address = EARTH_SEARCH
    else:
        item, access = original, native_tokens
        metadata = path_for(row, "metadata.xml", where)
        address = item["assets"]["product-metadata"]["href"]
        if not metadata.exists():
            with requests.get(signed(address, access), timeout=(10, 24), stream=True) as response:
                response.raise_for_status()
                payload = response.raw.read(2_000_001)
            if len(payload) > 2_000_000:
                raise ValueError("The original product metadata exceeds the expected size")
            metadata.write_bytes(payload)
        physics = metadata_offset(metadata)
    layers = [tile(path_for(row, f"{band}.tif", where), item["assets"][band]["href"], band, reference, access, physics)
              for band in CODES]
    if any(layer["status"] != "ok" for layer in layers):
        raise ValueError("The original alternative atmosphere files are incomplete")
    native = {code: cut_sentinel(row, item, access, reference, code, directory=DATA / "spatial")
              for code in ("B03", "B04", "B08", "B8A")}
    return {"alt_sentinel": item["id"], "metadata_source": address, "metadata": metadata.relative_to(ROOT).as_posix(),
            "xml_sha256": checksum(metadata), "metadata_kind": metadata.suffix, "native_scale": physics,
            "catalogue": source["catalogue"], "catalogue_sha256": source["sha256"], "layers": layers}, native


def optical_day(row, advanced, input_catalogue, official_tokens, msi_receipt, native_tokens, exact):
    area, day = row["area"], row["day"]
    location = row["center_lon_lat"]
    read_before = {(r["side"], r["band"]): r for r in advanced["layers"]}
    hls = []
    for side, key in (("l", "landsat"), ("s", "sentinel")):
        for band in dict.fromkeys((*LAYERS[side], *ADDITIONAL[side])):
            original = read_before.get((side, band))
            if original is not None:
                hls.append(original)
            else:
                hls.append(masked_grid_crop(area, day, side, band, input_catalogue[row[key]], official_tokens,
                                            destination=DATA / "hls", center=location, path_root=ROOT))
    if failed := [(r["side"], r["band"], r.get("error")) for r in hls if r["status"] != "ok"]:
        return row | {"status": "incomplete_hls_windows", "layers": hls, "failed": failed}
    anchor = next(r for r in hls if (r["side"], r["band"]) == ("l", "B04"))
    verify_source(ROOT / anchor["path"], anchor["sha256"])
    with rasterio.open(ROOT / anchor["path"]) as f:
        frame = f.shape, f.transform, f.crs
    hls = [equal_header(r, frame, DATA / "normalized_hls") for r in hls]
    source, sentinel = msi_receipt
    derived, raw = native_assets(row, frame, source, sentinel, native_tokens)
    c2 = ROOT / exact["c2_catalogue"]["path"]
    verify_source(c2, exact["c2_catalogue"]["sha256"])
    item = read(c2)
    meta = item["properties"]
    if item["id"] != exact["native_c2_l2_id"] or row["landsat_level1_scene"] != exact["level1_id_in_hls_source_header"]:
        raise ValueError("The optical product names a different C2 original mosaic contributor")
    wrs = {"area": area, "date": day, "landsat_hls": row["landsat"], "landsat_c2": item["id"],
           "landsat_platform": row["landsat_platform"], "quantization": derived["native_scale"],
           **{f"native_wrs_{k}": meta[f"proj:{k}"] for k in ("transform", "shape", "epsg")}}
    red = item["assets"]["red"]["href"]
    auth = authorization_key(red)
    with requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{auth[0]}/{auth[1]}", timeout=(8, 20)) as response:
        response.raise_for_status()
        red_token = response.json()["token"]
    green_qa = [record for record in exact["original_c2_rasters"] if record["band"] in ("green", "qa_pixel")]
    size = asset(green_qa, "l", "green")[1][0][0]
    comparison = crop(area, day, "l", "red", item, {auth: red_token}, destination=DATA / "oli_visible",
                      center=location, path_root=ROOT, window_size=size)
    if comparison["status"] != "ok":
        raise ValueError("The original C2 geometry control red crop is unavailable")
    native_oli = {"stac": exact["c2_catalogue"]["path"], "stac_sha256": exact["c2_catalogue"]["sha256"], "layers": [*green_qa, comparison]}
    return row | {"status": "ok", "layers": hls, "alternate": derived, "wrs": wrs, "raw_native_assets": raw, "native_oli": native_oli}


def collect():
    if SCORE_LOCK.exists():
        raise FileExistsError("Scoring has frozen the actual numerical input files")
    plan = verified_plan()
    ready = read(MSI_RECOVERED)
    atlas, _ = hls_catalogues()
    rows = [row for group in plan["sites"].values() for row in group]
    tables = by_date(read(quality.OUT)["records"])
    exact = by_date(read(native_ties.OUT)["dates"])
    receipt = by_date(ready["dates"])
    optics = {key: (r, read(ROOT / r["catalogue"])) for key, r in receipt.items() if r["status"] == "catalogue_match"}
    hls_access = credentials([(row["day"], 0, atlas[row["landsat"]], atlas[row["sentinel"]]) for row in rows])
    msi_access = tokens(item for r, item in optics.values() if r["provider"] == "planetary_computer")
    for path in (DATA / "hls", DATA / "spatial", DATA / "oli_visible"):
        path.mkdir(parents=True, exist_ok=True)

    def one(row):
        area, day = row["area"], row["day"]
        key = area, day
        if key not in optics:
            return row | {"status": "no_registered_native_msi_companion"}
        try:
            answer = optical_day(row, tables[key], atlas, hls_access, optics[key], msi_access, exact[key])
        except (OSError, KeyError, ValueError, RequestException, rasterio.errors.RasterioError) as error:
            answer = row | {"status": "read_error", "error": str(error)[:200] if type(error) in (ValueError, KeyError) else type(error).__name__}
        print(area, day, answer["status"], answer.get("error", answer.get("failed", "")), flush=True)
        return answer

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(one, rows))
    write_json(INPUTS, {"freeze_sha256": checksum(PLAN), "n_requested": len(rows), "dates": records})
    print({area: sum(r["status"] == "ok" and r["area"] == area for r in records) for area in plan["sites"]}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("catalogue", "recover-catalogue", "collect"), default="catalogue", nargs="?")
    {"catalogue": catalogue, "recover-catalogue": recover_catalogue, "collect": collect}[cli.parse_args().action]()
