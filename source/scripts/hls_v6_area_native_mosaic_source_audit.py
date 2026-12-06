"""Resolve the actual local Landsat input of a mosaicked HLS tile before product scoring."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pyproj import Transformer
import rasterio
import requests
from shapely import transform
from shapely.geometry import box, shape

import hls_v6_area_native_fresh_execution as fresh
from hls_v5_products import checksum
from hls_v6_inputs import ROOT, STAC, write_json
from scientific_replay import verify_source


OUT = fresh.BASE / "EXACT_LOCAL_MOSAIC_SOURCES.json"
STAC_RECORDS = fresh.EXT / "checked_mosaic_footprints"
PRIOR = fresh.BASE / "HLS_NATIVE_INPUTS_BEFORE_MOSAIC_AUDIT.json"
original_verifier = fresh.optical.verify_landsat_identity


def visible_grid(case):
    mask = next(r for r in case["layers"] if (r["side"], r["band"]) == ("l", "Fmask"))
    path = ROOT/mask["path"]
    verify_source(path, mask["sha256"])
    with rasterio.open(path) as layer:
        geographical = Transformer.from_crs(layer.crs, 4326, always_xy=True)
        polygon = transform(box(*layer.bounds), geographical.transform, interleaved=False)
    return polygon, mask


def original_footprint(landsat):
    spacecraft, _, wrs, stamp, _, collection, tier = landsat.split("_")
    for level2 in ("L2SP", "L2SR"):
        identity = f"{spacecraft}_{level2}_{wrs}_{stamp}_{collection}_{tier}"
        target = STAC_RECORDS/f"{identity}.json"
        if not target.exists():
            base = STAC.removesuffix("/search")
            with requests.get(f"{base}/collections/landsat-c2-l2/items/{identity}", timeout=(8,20)) as response:
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                item = response.json()
            if item["id"] != identity:
                raise ValueError("An unexpected acquisition replaced the specified Landsat C2 scene")
            write_json(target, item)
        return json.loads(target.read_bytes()), target
    raise ValueError(f"No independent footprint exists for {landsat}")


def exact_association(case, planned):
    a, d = case["area"], case["day"]
    header = fresh.EXT/"spatial"/f"hls_tags_{a}_{d}.json"
    source = json.loads(header.read_bytes())
    cached = fresh.EXT/"spatial"/f"{a}_{d}_landsat_stac.json"
    grid = json.loads(cached.read_bytes())
    properties, native = grid["properties"], case["wrs"]
    raw_hls = next(r for r in case["layers"] if (r["side"],r["band"])==("l","B04"))
    if (source["source"] != raw_hls["source"] or case["landsat"] != planned["landsat"]
            or native["landsat_hls"] != case["landsat"] or native["landsat_c2"] != grid["id"]
            or any(native[f"native_wrs_{k}"] != properties[f"proj:{k}"] for k in ("epsg", "shape", "transform"))):
        raise ValueError("The vetted local grid or HLS optical identity has changed")
    dates = source["tags"]
    members = {p.strip(): pd.Timestamp(t.strip()) for p,t in zip(dates["LANDSAT_PRODUCT_ID"].split(";"),
                                                                  dates["SENSING_TIME"].split(";"), strict=True)}
    declared = planned["landsat_level1_scene"]
    matches = [p for p,t in members.items() if p.endswith("_02_T1") and fresh.optical.route.original_landsat_match(p, grid["id"])
               and abs((t-pd.Timestamp(properties["datetime"])).total_seconds())<2]
    if len(matches)!=1 or declared not in members:
        raise ValueError("The local catalogue acquisition is not one exact original Landsat contributor")
    local = matches[0]
    if local == declared or local.split("_")[2][:3] != declared.split("_")[2][:3]:
        raise ValueError("This adjustment only applies to a listed adjacent row of the same orbit")
    delay = abs((members[local]-members[declared]).total_seconds())
    footprint, mask = visible_grid(case)
    if delay > 60 or not shape(grid["geometry"]).covers(footprint):
        raise ValueError("One original orbit contributor must cover the entire real L30 window")
    digests = {p.relative_to(ROOT).as_posix(): checksum(p) for p in (header, cached)} | {mask["path"]:mask["sha256"]}
    for member in members:
        if member != local:
            item, path = original_footprint(member)
            if shape(item["geometry"]).intersects(footprint):
                raise ValueError("More than one original source overlaps the scoring footprint")
            digests[path.relative_to(ROOT).as_posix()] = checksum(path)
    return {"area": a, "day": d, "valid_local_l1_scene": local, "original_nearest_timestamp_l1_scene": declared,
            "adjacent_contributor_difference_seconds": delay, "local_grid_product": grid["id"],
            "local_footprint_covers_original_window": True, "other_contributors_disjoint_from_footprint": True,
            "source_file_hashes": digests}


def run():
    if OUT.exists() or (fresh.BASE/"NATIVE_PRODUCT_RESULTS.json").exists():
        raise FileExistsError("Audit the mosaic-source manifest only once before the area candidate is scored")
    STAC_RECORDS.mkdir(parents=True, exist_ok=True)
    with fresh.paths():
        with fresh.optical.paths():
            fixed = fresh.optical.route.lock()
        window = json.loads(fresh.optical.HLS.read_bytes())
        verify_source(fresh.PLAN, window["freeze_sha256"])
        prior = {(r["area"],r["day"]):r for r in fresh.optical.candidates(fixed)}
        unresolved = []
        for row in window["dates"]:
            key = row["area"],row["day"]
            if row["status"] != "ok":
                continue
            try:
                original_verifier(row, prior[key]["landsat_level1_scene"])
            except ValueError:
                unresolved.append((row, prior[key]))
        with ThreadPoolExecutor(max_workers=6) as pool:
            associations = list(pool.map(lambda x: exact_association(*x), unresolved))
        by_date = {(r["area"],r["day"]): r for r in associations}
        if not by_date:
            raise ValueError("No mosaic ambiguity was found in the retained native sources")
        PRIOR.write_bytes(fresh.optical.HLS.read_bytes())
        write_json(OUT, {"selection":"Check the unchanged frozen HLS footprint against all original same-orbit contributors",
                         "before_any_new_error_estimates": True, "time_utc": datetime.now(timezone.utc).isoformat(),
                         "freeze_sha256": checksum(fresh.PLAN), "original_optical_manifest_sha256": checksum(PRIOR),
                         "audit_code_sha256": checksum(Path(__file__)), "mosaic_sources": associations})

        def checked(case, original):
            key = case["area"], case["day"]
            detail = by_date.get(key)
            if detail is None:
                return original_verifier(case, original)
            if original != detail["original_nearest_timestamp_l1_scene"] or case["wrs"]["landsat_c2"] != detail["local_grid_product"]:
                raise ValueError("The reviewed registration or local source changed")
            for name, digest in detail["source_file_hashes"].items():
                verify_source(ROOT/name, digest)
            return detail["source_file_hashes"] | {OUT.relative_to(ROOT).as_posix(): checksum(OUT),
                        Path(__file__).relative_to(ROOT).as_posix(): checksum(Path(__file__))}

        with patch.object(fresh.optical, "verify_landsat_identity", checked):
            fresh.shared.audit.run()
            fresh.shared.acquisition.run()
    print("unique local contributors", len(associations), flush=True)


if __name__ == "__main__":
    run()
