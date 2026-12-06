"""Resolve exact or physically equivalent WRS supports for mosaicked HLS tiles."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from unittest.mock import patch

from affine import Affine
import numpy as np
import pandas as pd
from requests import RequestException
from shapely.geometry import shape

import hls_v6_area_native_mosaic_source_audit as previous
import hls_v6_sedoo_pan_optical as optical
from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
from scientific_replay import verify_source


OUT = optical.BASE / "WRS_SOURCE_AUDIT.json"
CATALOGUES = optical.DATA / "checked_wrs_footprints"


def has_equivalent_grid(fixed, alternative):
    if alternative["proj:epsg"] != fixed["proj:epsg"]:
        return False
    a = Affine(*fixed["proj:transform"][:6])
    b = Affine(*alternative["proj:transform"][:6])
    change = ~a*b
    return (np.allclose((change.a, change.b, change.d, change.e), (1., 0., 0., 1.), atol=1e-8, rtol=0)
            and np.allclose((change.c, change.f), np.rint((change.c, change.f)), atol=1e-8, rtol=0))


def candidate_sources(row, original):
    area, day = row["area"], row["day"]
    fname = optical.DATA/"spatial"/f"{area}_{day}_landsat_stac.json"
    hname = optical.DATA/"spatial"/f"hls_tags_{area}_{day}.json"
    local, header = (json.loads(path.read_bytes()) for path in (fname, hname))
    properties = local["properties"]
    optical_receipt = next(r for r in row["layers"] if (r["side"], r["band"]) == ("l", "B04"))
    if (header["source"] != optical_receipt["source"] or local["id"] != row["wrs"]["landsat_c2"]
            or any(properties[f"proj:{k}"] != row["wrs"][f"native_wrs_{k}"] for k in ("epsg", "shape", "transform"))):
        raise ValueError("The HLS tile and its actual native support changed")
    original_pan = original["landsat_level1_scene"]
    times = {v.strip(): pd.Timestamp(t.strip()) for v,t in zip(header["tags"]["LANDSAT_PRODUCT_ID"].split(";"),
                                                              header["tags"]["SENSING_TIME"].split(";"), strict=True)}
    ids = [name for name, t in times.items() if optical.execution.route.original_landsat_match(name, local["id"])
           and abs((t-pd.Timestamp(properties["datetime"])).total_seconds()) < 2.]
    if len(ids) != 1 or original_pan not in times:
        raise ValueError("There is no unique listed real acquisition for the native Landsat grid")
    matching = ids[0]
    orbit = lambda identity: (identity.split("_")[0], identity.split("_")[2][:3], identity.split("_")[3])
    if any(orbit(matching) != orbit(v) or abs((t-times[matching]).total_seconds()) > 60.
           or not v.endswith("_02_T1") for v,t in times.items()):
        raise ValueError("The HLS mosaic combines different instruments, passes, or precision tiers")
    polygon, mask = previous.visible_grid(row)
    spans, links = [], {p.relative_to(ROOT).as_posix(): checksum(p) for p in (fname, hname)}
    if not shape(local["geometry"]).covers(polygon):
        raise ValueError("The actual C2 scene does not cover the registered analysis window")
    for scene in times:
        if scene == matching:
            continue
        record, path = previous.original_footprint(scene)
        overlap = shape(record["geometry"]).intersects(polygon)
        equivalent = has_equivalent_grid(properties, record["properties"]) if overlap else None
        spans.append({"original_level1_scene": scene, "intersects": overlap, "has_equivalent_30m_pixel_grid": equivalent})
        links[path.relative_to(ROOT).as_posix()] = checksum(path)
        if overlap and not equivalent:
            raise ValueError("Two overlapping original contributors have different native 30 m supports")
    return {"area": area, "day": day, "source_status": "proven_native_grid",
            "registered_nearest_named_source": original_pan, "local_verified_wrs_scene": matching,
            "local_native_c2_id": local["id"], "local_source_covers_all_fixed_pixels": True,
            "additional_sources": spans, "difference_seconds": abs((times[matching]-times[original_pan]).total_seconds()),
            "original_authority_sha256": links | {mask["path"]: mask["sha256"]}}


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    plan = json.loads(optical.PLAN.read_bytes())
    received = json.loads(optical.INPUTS.read_bytes())
    verify_source(optical.LOCK, received["freeze_sha256"])
    fixed = {(r["area"], r["day"]): r for group in plan["sites"].values() for r in group}
    CATALOGUES.mkdir(exist_ok=True)

    def check(row):
        a,d = row["area"],row["day"]
        if row["status"] != "ok":
            return {"area": a, "day": d, "source_status": "incomplete_optical_inputs", "optical_status": row["status"]}
        try:
            record = candidate_sources(row, fixed[a,d])
            print(a,d,record["source_status"],[(t["intersects"],t["has_equivalent_30m_pixel_grid"])
                                               for t in record["additional_sources"]],flush=True)
            return record
        except (ValueError, OSError, RequestException, KeyError) as failure:
            print(a,d,str(failure).split("?")[0][:180],flush=True)
            return {"area": a,"day": d,"source_status": "not_proven","error": str(failure).split("?")[0][:400]}

    with patch.object(previous, "STAC_RECORDS", CATALOGUES):
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(check, received["dates"]))
    counts = {area: sum(r["area"] == area and r["source_status"] == "proven_native_grid" for r in results)
              for area in plan["sites"]}
    write_json(OUT, {"scope": "original HLS tags with actual full-window WRS support or congruent footprints",
                     "cohort_sha256": checksum(optical.PLAN), "optical_manifest_sha256": checksum(optical.INPUTS),
                     "checked_utc": datetime.now(timezone.utc).isoformat(), "usable_by_region": counts, "dates": results})
    print(counts, flush=True)


if __name__ == "__main__":
    run()
