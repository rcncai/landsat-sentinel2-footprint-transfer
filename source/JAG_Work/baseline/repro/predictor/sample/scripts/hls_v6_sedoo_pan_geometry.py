"""Compare true 15 m and native 30 m geometry before reading product scores."""

from concurrent.futures import ThreadPoolExecutor
import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.enums import Resampling

import hls_v6_area_native_multispectral_geometry as physical
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_area_swir_offset_development as independent
import hls_v6_paired_native_statistics as paired
import hls_v6_prospective_switch_intervals as anchors
import hls_v6_sedoo_pan_cohort as cohort
import hls_v6_sedoo_pan_optical as optical
import hls_v6_sedoo_pan_wrs_audit as wrs
from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset, write_raster
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = optical.BASE / "INDEPENDENT_GEOMETRY_AND_OFFSETS.json"
LANDSAT = optical.BASE / "NATIVE_LANDSAT_VISIBLE_INPUTS.json"
MASKS = optical.DATA / "pan_masks"
PAN = "actual_15m_pan_geometry"
VISIBLE = "native_30m_visible_geometry"
SWIR = "same_date_swir1_geometry"
MEAN = "visible_and_swir1_mean_geometry"
SHIFT = independent.SHIFT


def panchromatic_window(case, row):
    band, mask = (row[k] for k in ("p_bands", "p_mask"))
    for source in (band, mask):
        verify_source(ROOT/source["path"], source["sha256"])
    with rasterio.open(ROOT/band["path"]) as pan, rasterio.open(ROOT/mask["path"]) as qa:
        grid = pan.shape, pan.transform, pan.crs
        if grid != (qa.shape, qa.transform, qa.crs):
            raise ValueError("Archive B8 and masks use different grids")
        visible = pan.read(1, masked=True).filled(-10000)
        old = qa.read(1)
    flags, other = asset(case["layers"], "l", "Fmask")
    hls = remap(flags, *other[1:], *grid, Resampling.nearest)
    good = np.isfinite(hls) & ((np.nan_to_num(hls, nan=255.).astype(np.uint16)&63)==0)
    ready = (old == 0) & (visible > 0) & good
    file = MASKS / f"{row['area']}_{row['day']}_B8_registered_quality.tif"
    quality = write_raster(file, grid, (~ready).astype(np.int16)[None],
                           ("Official L30 and archive PAN valid support, 0 clear",), dtype="int16")
    return {"p_bands": band, "p_mask": quality}


def measure(scene, raw, green, Landsat, qualification):
    a, day = scene["area"], scene["day"]
    p = panchromatic_window(scene, raw)
    primary = optical.execution.route.original_displacement(scene, green, p)
    other = physical.measured_offsets(scene, p, green, Landsat)
    shortwave = swir.raster_inputs(scene)
    lattice = asset(scene["layers"], "s", "B04")[1]
    direct = independent.displacement(shortwave[swir.SWIR1], lattice, other[physical.MULTI])
    mixed = [{SHIFT: np.mean([x[SHIFT], y[SHIFT]], axis=0).tolist()}
             for x, y in zip(other[physical.MULTI], direct, strict=True)]
    methods = {PAN: primary, VISIBLE: other[physical.MULTI], SWIR: direct, MEAN: mixed,
               physical.PAN: other[physical.PAN], physical.DEGRADED: other[physical.DEGRADED], physical.ZERO: other[physical.ZERO]}
    outcomes = independent.independent_swir2(shortwave[swir.SWIR2], methods, anchors.anchor_support(qualification), lattice)
    return {"area": a, "day": day, "status": "scored_geometry",
            "panchromatic": p, "sentinel_visible": green, "offsets": methods, "independent_swir2": outcomes}


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    trial = json.loads(optical.PLAN.read_bytes())
    received = json.loads(optical.INPUTS.read_bytes())
    verify_source(optical.LOCK, received["freeze_sha256"])
    native_grids = json.loads(wrs.OUT.read_bytes())
    verify_source(optical.INPUTS, native_grids["optical_manifest_sha256"])
    raw = json.loads(optical.PAN.read_bytes())
    verify_source(optical.PLAN, raw["freeze_sha256"])
    training = {(r["area"], r["day"]): r for r in json.loads(cohort.QUALITY.read_bytes())["records"]}
    known = {(r["area"], r["day"]): r for r in native_grids["dates"] if r["source_status"] == "proven_native_grid"}
    cases = {(r["area"], r["day"]): r for r in received["dates"] if (r["area"], r["day"]) in known}
    records = [r | {"site": r["area"]} for r in cases.values()]
    panchromatic = {(r["area"], r["day"]): r for r in raw["dates"]}
    with optical.settings(), patch.multiple(physical, INPUTS=LANDSAT, DATA=optical.DATA/"landsat_visible"):
        for key, detail in known.items():
            if cases[key]["wrs"]["landsat_c2"] != detail["local_native_c2_id"]:
                raise ValueError("The source of the native visible bands changed after the WRS grid audit")
            for name, digest in detail["original_authority_sha256"].items():
                verify_source(ROOT/name, digest)
        with patch.multiple(physical.historical, EXT=optical.DATA, LOCK=optical.LOCK):
            physical.collect(trial, cases, records)
        green = optical.execution.route.acquire_green(records, optical.DATA)
    native = {(r["area"], r["day"]): r for r in json.loads(LANDSAT.read_bytes())["records"]}
    MASKS.mkdir(exist_ok=True)

    def audit(item):
        key, row = item
        try:
            result = measure(row, panchromatic[key], green[":".join(key)], native[key], training[key])
            print(*key, len(result["independent_swir2"]), flush=True)
            return result
        except (ValueError, OSError, KeyError) as failure:
            print(*key, type(failure).__name__, flush=True)
            return {"area": key[0], "day": key[1], "status": "geometry_unavailable", "reason": str(failure)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(audit, sorted(cases.items())))
    records = []
    for row in rows:
        eligible = row.get("independent_swir2")
        if eligible:
            records.append({"area": row["area"], "day": row["day"],
                            "scores": {name: {"mae": fmean(fold["loss"][name] for fold in eligible)}
                                       for name in row["offsets"]}})
    with patch.multiple(paired, CANDIDATE=PAN, METRICS=("mae",)):
        result = paired.robust_summary(records)
    write_json(OUT, {"scope": "frozen cohort; first scoring uses independent second SWIR as a geometric indicator",
                     "product_scores_computed": 0, "optical_lock_sha256": checksum(optical.LOCK),
                     "optical_inputs_sha256": checksum(optical.INPUTS), "native_wrs_grid_audit_sha256": checksum(wrs.OUT),
                     "dates": rows, "geometry": result})
    print(result.get("n_by_area"), flush=True)


if __name__ == "__main__":
    run()
