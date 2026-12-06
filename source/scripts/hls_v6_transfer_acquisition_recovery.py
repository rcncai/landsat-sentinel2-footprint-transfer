"""Recover documented source metadata for the fixed second geographic panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
from xml.etree import ElementTree

import pandas as pd
from pyproj import Transformer
import rasterio
import requests
from shapely.geometry import box, shape
from shapely.ops import transform

import hls_v6_native_external as reader
import hls_v6_transfer_external as study
from hls_v5_products import checksum
from hls_v6_atmosphere import BAND_IDS, quantification
from hls_v6_external_wrs_recovery import URL, search
from hls_v6_inputs import RESULTS, ROOT, write_json


REPORT = RESULTS / "NATIVE_EXTERNAL_TRANSFER2_SOURCE_RECOVERY.json"
PATHS = study.EXT / "spatial"
ANGLE_FILES = study.EXT / "hls_normalized_geometry"


def metadata_offset(source):
    xml = ElementTree.parse(source).getroot()
    tags = {z.tag.rsplit("}", 1)[-1]: z.text for z in xml.iter()}
    baseline = float(tags["PROCESSING_BASELINE"])
    if baseline >= 4. or "BOA_ADD_OFFSET" in tags:
        return quantification(source)
    # ESA added a reflectance offset at PB 04.00. Earlier nonzero DNs had zero additive correction.
    return {"reflectance": float(tags["BOA_QUANTIFICATION_VALUE"]), "aot": float(tags["AOT_QUANTIFICATION_VALUE"]),
            "offsets": {b: 0. for b in (*BAND_IDS, "B08")}}


def exact_usgs_geometry(r, coordinates):
    prefix = f"{r['area']}_{r['day']}"
    target = PATHS / f"{prefix}_landsat_stac.json"
    tags = PATHS / f"hls_tags_{prefix}.json"
    reference = ANGLE_FILES / f"{prefix}_l_B04.tif"
    if target.is_file() or not tags.is_file() or not reference.is_file():
        return {"prefix": prefix, "status": "already_complete_or_no_source_identifier"}
    tag = json.loads(tags.read_bytes())["tags"]
    items = list(zip((i.strip() for i in tag["LANDSAT_PRODUCT_ID"].split(";")),
                     (pd.Timestamp(t.strip()) for t in tag["SENSING_TIME"].split(";")), strict=True))
    exact = [(i, t) for i, t in items if i.endswith("_T1")]
    if not exact:
        return {"prefix": prefix, "status": "original_RT_or_T2_scene_not_replaced", "original_ids": [i for i, _ in items]}
    with rasterio.open(reference) as grid:
        reproject = Transformer.from_crs(grid.crs, 4326, always_xy=True)
        roi = transform(reproject.transform, box(*grid.bounds))
    good = []
    footprint_key = ("proj:epsg", "proj:shape", "proj:transform")
    reports = []
    for source, stamp in exact:
        link = URL.removesuffix("/search")+f"/collections/landsat-c2l1/items/{source}"
        with requests.get(link, timeout=(8, 20)) as res:
            reports.append({"source": link, "http_status": res.status_code})
            if res.status_code != 200:
                continue
            level1 = res.json()
        intersection = shape(level1["geometry"]).intersection(roi).area/roi.area
        actual_time = pd.Timestamp(level1["properties"]["datetime"])
        reports[-1] |= {"intersection_fraction": intersection, "exact_sensing_difference_seconds": abs((actual_time-stamp).total_seconds())}
        if intersection <= 0 or level1["id"] != source or abs((actual_time-stamp).total_seconds()) > 2:
            continue
        results = search("landsat-c2l2-sr", coordinates, r["day"])
        for c in results["features"]:
            p, q = c["properties"], level1["properties"]
            if (c["id"].endswith("_T1_SR") and c["id"].split("_")[2:4] == source.split("_")[2:4]
                    and c["id"].split("_")[0] == source.split("_")[0]
                    and abs((pd.Timestamp(p["datetime"])-stamp).total_seconds()) <= 2
                    and all(p[key] == q[key] for key in footprint_key)):
                good.append((intersection, level1, c, link))
    if not good:
        return {"prefix": prefix, "status": "could_not_verify_exact_hls_source_grid", "attempts": reports}
    fraction, l1, l2, link = max(good, key=lambda z: (z[0], z[1]["id"]))
    l1file = PATHS / f"{prefix}_original_usgs_l1.json"
    write_json(l1file, l1)
    write_json(target, l2 | {"identical_acquisition_l1_id": l1["id"], "verified_source": "USGS LandsatLook"})
    return {"prefix": prefix, "status": "verified_exact_source_scene", "fraction": fraction, "link": link,
            "verified_grid": [target.relative_to(ROOT).as_posix(), checksum(target)],
            "independent_level1": [l1file.relative_to(ROOT).as_posix(), checksum(l1file)]}


def run():
    registration = study.locked(check_catalogues=True)
    previously = json.loads(study.RECEIPT.read_bytes())
    if len(previously["dates"]) != sum(len(v) for v in registration["sites"].values()):
        raise ValueError("Run source recovery after the registered first acquisition has finished")
    attempts = [r for r in previously["dates"] if r["status"] == "read_error"]
    if not attempts:
        return
    for source, title in ((study.RECEIPT, "INPUTS"), (study.OUTCOME, "SCORE")):
        copy = RESULTS / f"NATIVE_EXTERNAL_TRANSFER2_FIRST_{title}.json"
        if source.is_file() and not copy.is_file():
            shutil.copyfile(source, copy)
    with ThreadPoolExecutor(max_workers=4) as pool:
        trials = list(pool.map(lambda r: exact_usgs_geometry(r, registration["centers"][r["area"]]), attempts))
    offsets = []
    for r in attempts:
        path = study.EXT / "sen2cor" / f"{r['area']}_{r['day']}_metadata.xml"
        if path.is_file():
            fields = metadata_offset(path)
            if fields["offsets"].get("B08") == 0.:
                offsets.append({"area": r["area"], "day": r["day"], "offset": 0.,
                                "xml": [path.relative_to(ROOT).as_posix(), checksum(path)]})
    write_json(REPORT, {"registration_sha256": checksum(study.REGISTRATION), "exact_same_original_wrs_trials": trials,
                       "official_pre_pb04_zero_offsets": offsets,
                       "esa_notice": "https://sentiwiki.copernicus.eu/web/s2-products"})
    if not offsets and not any(r["status"] == "verified_exact_source_scene" for r in trials):
        return
    default = reader.quantification
    reader.quantification = metadata_offset
    try:
        study.collect()
    finally:
        reader.quantification = default
    study.score()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
