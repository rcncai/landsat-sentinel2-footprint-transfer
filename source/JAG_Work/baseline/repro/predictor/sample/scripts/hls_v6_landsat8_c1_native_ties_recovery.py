"""Recover blind Landsat 8 source geometry using adjacent rows or wider visible training."""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests
from shapely.geometry import shape

import hls_v6_landsat8_c1_c2_native_ties as ties
import hls_v6_landsat8_collection1_source as archives
from hls_v6_sedoo_pan_wrs_audit import has_equivalent_grid
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, write_json


OUT = RESULTS / "PAN_AREA_LANDSAT8_C1_C2_NATIVE_TIES_RECOVERY.json"
WIDE = ties.DATA / "wider_blind_visible_windows"
MISSING = "The exact Collection 2 Landsat scene lacks full native footprint coverage"
LOW_SUPPORT = "Too little independent PAN and MSI support in the calibration half"


def same_orbit_candidates(row):
    chosen = row["collection1_candidates"][0]["original_acquisition_collection2"]
    tags = row["exact_source_header"]["original_hls_landsat_header"]
    members = {name.strip(): pd.Timestamp(when.strip()) for name, when in
               zip(tags["LANDSAT_PRODUCT_ID"].split(";"), tags["SENSING_TIME"].split(";"), strict=True)}
    a, _, field, day, _, _, _ = chosen.split("_")
    for alternative, time in members.items():
        if alternative == chosen or not alternative.endswith("_02_T1"):
            continue
        sensor, _, bin_name, date, _, _, _ = alternative.split("_")
        seconds = abs((time - members[chosen]).total_seconds())
        if (sensor, bin_name[:3], date) == (a, field[:3], day) and abs(int(bin_name[3:]) - int(field[3:])) == 1 and seconds <= 60.:
            source = archives.public_scene(alternative)
            if source is not None:
                yield source, seconds


def recover(row, previous, center):
    if previous.get("reason") == MISSING:
        for candidate, separation in same_orbit_candidates(row):
            original_id = row["collection1_candidates"][0]["original_acquisition_collection2"]
            prior_grid, _ = ties.official.original_footprint(original_id)
            alternate_grid, _ = ties.official.original_footprint(candidate["original_acquisition_collection2"])
            footprint, _ = ties.official.visible_grid(row)
            overlaps = shape(prior_grid["geometry"]).intersects(footprint)
            equivalent = has_equivalent_grid(prior_grid["properties"], alternate_grid["properties"])
            if overlaps and not equivalent:
                return previous | {"followup_reason": "overlapping same-orbit C2 source rows change native pixel support"}
            proof = ties.align_blind(row | {"collection1_candidates": [candidate]}, center)
            proof["blind_recovery"] = {"using_official_neighboring_row": True, "difference_from_nominal_seconds": separation,
                                      "original_hls_source": original_id, "nominal_row_overlaps_the_window": overlaps,
                                      "original_rows_share_the_same_native_lattice": equivalent}
            return proof
        return previous | {"followup_reason": "no publicly indexed original C1 scene on the adjacent named C2 row"}
    if previous.get("reason") == LOW_SUPPORT:
        ordinary = ties.crop

        def extended(*args, **kwargs):
            return ordinary(*args, **(kwargs | {"destination": WIDE, "window_size": 204}))

        with patch.object(ties, "crop", extended):
            proof = ties.align_blind(row, center)
        proof["blind_recovery"] = {"non_target_calibration_window_pixels": 204,
                                  "assessment_window_in_fixed_HLS_qualifications_pixels": 160,
                                  "minimum_training_observations_retained": 4000}
        return proof
    return previous


def run():
    quality = json.loads(ties.screen.OUT.read_bytes())
    original = json.loads(ties.OUT.read_bytes())
    scenes = {(r["area"], r["day"]): r for r in quality["records"]}
    WIDE.mkdir(exist_ok=True)
    dates = []
    with patch.object(ties.official, "STAC_RECORDS", ties.DATA):
        for entry in original["dates"]:
            a, d = entry["area"], entry["day"]
            if entry["status"] == "actual_independent_native_blue_green_test":
                dates.append(entry)
                continue
            try:
                outcome = recover(scenes[a, d], entry, quality["centers"][a])
            except (requests.RequestException, OSError, KeyError, ValueError, ties.rasterio.errors.RasterioError) as fail:
                label = str(fail)[:180] if type(fail) is ValueError else type(fail).__name__
                outcome = entry | {"followup_reason": label}
            dates.append(outcome)
            print(a, d, outcome["status"], outcome.get("followup_reason", ""), flush=True)
    count = {a: sum(row["area"] == a and row["status"] == "actual_independent_native_blue_green_test" for row in dates)
             for a in original["actual_source_counts"]}
    write_json(OUT, {"scope": "recovery of actual blind source coverage, with no target red or NIR pixels opened",
                     "previous_blind_source_sha256": checksum(ties.OUT), "script_sha256": checksum(Path(__file__)),
                     "target_red_nir_values_decoded": 0, "actual_source_counts": count, "dates": dates})
    print(count, flush=True)


if __name__ == "__main__":
    run()
