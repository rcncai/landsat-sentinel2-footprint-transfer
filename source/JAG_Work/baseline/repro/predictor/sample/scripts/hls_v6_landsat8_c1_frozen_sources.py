"""Freeze the two source-qualified Landsat 8 regions and real switch candidates."""

import json
from pathlib import Path
from unittest.mock import patch

import hls_v6_area_native_fresh_screen as hls_windows
import hls_v6_landsat8_c1_native_ties_recovery as recovered
import hls_v6_landsat8_c1_quality_geometry as quality
import hls_v6_landsat8_collection1_source as archive
import hls_v6_prospective_switch_intervals as switch
import hls_v6_sedoo_pan_optical as study
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import verify_source


PLAN = RESULTS / "PAN_AREA_LANDSAT8_C1_FROZEN_SOURCE_COHORT.json"
TIES = RESULTS / "PAN_AREA_LANDSAT8_C1_FROZEN_SWITCH_INTERVALS.json"
DATA = R6 / "landsat8_c1_frozen_switch_quality"


def source_receipts(entry):
    return (*entry["original_c1_rasters"].values(), *entry["original_c2_rasters"], entry["original_c1_mtl"],
            entry["c2_catalogue"], entry["quality_window"])


def registration():
    scenes = json.loads(recovered.OUT.read_bytes())
    spatial = json.loads(quality.OUT.read_bytes())
    base = json.loads(study.PLAN.read_bytes())
    min_dates = base["min_dates_per_region"]
    qualified = sorted(a for a, count in scenes["actual_source_counts"].items() if count >= min_dates)
    if len(qualified) != 2 or base["maximum_gap_days_for_temporal_application"] != switch.MAXIMUM_GAP:
        raise ValueError("The historical-source panel does not fulfill the registered date and region support")
    catalogued = {(r["area"], r["day"]): r for r in spatial["records"]}
    selected = [r for r in scenes["dates"] if r["area"] in qualified and r["status"] == "actual_independent_native_blue_green_test"]
    sites = {a: [] for a in qualified}
    digests = {p.relative_to(ROOT).as_posix(): checksum(p) for p in (recovered.OUT, quality.OUT, study.PLAN, Path(__file__))}
    for entry in selected:
        a, day = entry["area"], entry["day"]
        known = catalogued[a, day]
        for source in (*source_receipts(entry), *known["layers"]):
            verify_source(ROOT / source["path"], source["sha256"])
            digests[source["path"]] = source["sha256"]
        sites[a].append({"day": day, "landsat": known["landsat"], "sentinel": known["sentinel"],
                         "original_hls_local_c2_scene": entry["level1_id_in_hls_source_header"],
                         "landsat_platform": known["landsat_platform"], "sentinel_platform": known["sentinel_platform"]})
    centers = {a: spatial["centers"][a] for a in qualified}
    separation = archive.GEODESIC.inv(*centers[qualified[0]], *centers[qualified[1]])[2] / 1000.
    if separation < 500.:
        raise ValueError("The two new candidate regions are too close")
    return {"scope": "source-only independent geography and switch preparation; reflectance targets remain blinded",
            "centers": centers, "regions_separation_km": separation, "sites": sites,
            "methods_to_be_registered_in_optical_execution": True, "max_gap_days": switch.MAXIMUM_GAP,
            "observed_target_red_nir_pixels": 0, "source_receipts_sha256": digests}


def retain_history(plan):
    records = json.loads(archive.OUT.read_bytes())["source_metadata_sha256"]
    for a, rows in plan["sites"].items():
        years = {row["day"][:4] for row in rows}
        for year in sorted(years):
            origin = R6 / f"stac_pan_l8_c1_{year}_{a}.json"
            verify_source(origin, records[origin.relative_to(ROOT).as_posix()])
            alias = R6 / f"stac_band_blend_{year}_{a}.json"
            if not alias.exists():
                alias.write_bytes(origin.read_bytes())
            verify_source(alias, checksum(origin))


def run():
    plan = registration()
    if PLAN.exists():
        if json.loads(PLAN.read_bytes()) != plan:
            raise ValueError("A frozen blind Landsat 8 cohort changed")
    else:
        write_json(PLAN, plan)
    print({a: len(rows) for a, rows in plan["sites"].items()}, plan["regions_separation_km"], checksum(PLAN), flush=True)
    retain_history(plan)
    with patch.multiple(switch, PLAN=PLAN, OUT=TIES, DATA=DATA, ANCHORS=quality.OUT, crop=hls_windows.masked_grid_crop):
        switch.run("replay" if TIES.exists() else "register")


if __name__ == "__main__":
    run()
