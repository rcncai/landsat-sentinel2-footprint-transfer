"""Freeze two independent PAN cohorts and verify dated visible source matches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path

from pyproj import Geod
from requests import RequestException

import hls_v6_area_prospective_plan as original
import hls_v6_sedoo_pan_archive as archive
import hls_v6_sedoo_pan_visible_audit as provenance
from hls_v5_products import checksum, credentials
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


QUALITY = RESULTS / "PAN_AREA_SEDOO_HLS_QUALITY_EXPANDED.json"
DATES = RESULTS / "PAN_AREA_SEDOO_ARCHIVE_ELIGIBILITY_EXPANDED.json"
COVER = RESULTS / "PAN_AREA_SEDOO_LANDCOVER_QUALIFIED.json"
PLAN = RESULTS / "PAN_AREA_SEDOO_BLIND_COHORT.json"
RECEIPT = RESULTS / "PAN_AREA_SEDOO_COHORT_VISIBLE_MATCH.json"
GEODESIC = Geod(ellps="WGS84")


def read(path):
    return json.loads(path.read_bytes())


def register():
    if PLAN.exists() or RECEIPT.exists():
        raise FileExistsError("Keep the original independent geography and chronology")
    for field, locked in (("catalogue_screen_sha256", DATES),):
        verify_source(locked, read(QUALITY)[field])
    earlier = read(original.OUT)
    fields = ("min_dates_per_region", "desired_dates_per_region", "donor_budget", "ndvi_gain_over_official",
              "ndvi_noninferiority_margin", "nir_date_win_fraction", "maximum_gap_days_for_temporal_application")
    gates = {field: earlier[field] for field in fields}
    q = read(QUALITY)
    if q["pan_pixels_opened"] or q["target_reflectance_pixels_opened"]:
        raise ValueError("The cohort must be selected from blind source eligibility")
    world = read(COVER)
    verify_source(QUALITY, world["hls_ancillary_source_sha256"])
    profiles = {item["area"].lower(): item for item in world["areas"] if item["status"] == "ok"}
    quality_count = {a: x["dates_passing_necessary_masks_and_angles"] for a, x in q["summary"].items()}
    suitable = {key: item for key, item in profiles.items() if key in quality_count
                and quality_count[key] >= gates["min_dates_per_region"]
                and item["coverage_fraction"] >= .95 and item["tree_grass_crop_fraction"] >= .5}

    def geography(a, b):
        return GEODESIC.inv(*q["centers"][a], *q["centers"][b])[2]/1000.

    def vegetation_types(a):
        cover = suitable[a]["cover_fractions_of_window"]
        return cover.get("10", 0.) + cover.get("40", 0.)

    qualified_pairs = [pair for pair in combinations(sorted(suitable), 2) if geography(*pair) >= 500.]
    if not qualified_pairs:
        raise ValueError("Two well-supported and separated vegetated regions are not yet available")
    anchors = min(qualified_pairs, key=lambda p: (-min(quality_count[a] for a in p), -sum(quality_count[a] for a in p),
                                                     -min(vegetation_types(a) for a in p), p))
    scenes = {area: [
        original.planned_scene(r, q["centers"][area]) | {
            "archive_area": r["archive_area"], "source_archive": r["source_archive"],
            "archive_clear_fraction": r["archive_min_clear_fraction"]}
        for r in q["records"] if r["area"] == area and r["ancillary_qualification"].get("possible_held_quadrants", 0) > 0
    ] for area in anchors}
    source_receipts = {p.relative_to(ROOT).as_posix(): checksum(p)
                       for p in (QUALITY, DATES, COVER, original.OUT, Path(__file__), Path(archive.__file__), Path(provenance.__file__))}
    info = {filename: signature for filename, signature in q["source_metadata_sha256"].items()
            if any(filename.endswith(f"_{site}.json") for site in anchors)}
    layers = {a["path"]: a["sha256"] for r in q["records"] if any(
        r["area"] == site and r["day"] in {x["day"] for x in scenes[site]} for site in anchors)
        for a in r["layers"] if a["status"] == "ok"}
    cover = {suitable[a]["stored_crop"]["path"]: suitable[a]["stored_crop"]["sha256"] for a in anchors}
    for name, digest in (source_receipts | info | layers | cover).items():
        verify_source(ROOT/name, digest)
    result = gates | {
        "scope": "independent archived PAN cohort with no target receiver evaluation",
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "original_frozen_official_pan_request_sha256": checksum(original.OUT),
        "selection_details": ">=95% categorical coverage and >=50% tree, grass or cropland; maximize smaller then total date counts, then minimum tree/crop representation",
        "between_regions_km": geography(*anchors), "regions": scenes, "original_source_sha256": source_receipts | info | layers | cover,
        "locations": {a: q["centers"][a] for a in anchors}, "ready_by_quality_mask": {a: quality_count[a] for a in anchors},
        "worldcover_categorical_fractions": {a: suitable[a]["cover_fractions_of_window"] for a in anchors},
        "minimum_nontarget_pixels_per_band": provenance.MIN_PIXELS,
        "minimum_nontarget_correlation_per_band": provenance.MIN_CORRELATION,
        "target_red_or_nir_pixels_evaluated": 0,
    }
    write_json(PLAN, result)
    print(result["ready_by_quality_mask"], result["between_regions_km"], checksum(PLAN), flush=True)


def corroborate():
    if RECEIPT.exists():
        raise FileExistsError("Preserve the first result for all independent source matches")
    initial = read(PLAN)
    for filename, digest in initial["original_source_sha256"].items():
        verify_source(ROOT/filename, digest)
    observed = read(QUALITY)
    datasets = {r["archive"]: r for r in read(DATES)["source_archives"]}
    by_key = {(r["area"], r["day"]): r for r in observed["records"]}
    cases = [by_key[(r["area"], r["day"])] for region in initial["regions"].values() for r in region]
    catalogue = {r["id"]: r for file in observed["source_metadata_sha256"] for r in read(ROOT/file)["records"]
                 if any(file.endswith(f"_{a}.json") for a in initial["regions"])}
    auth = credentials([(r["day"], r["nominated_gap_minutes"], catalogue[r["landsat"]], catalogue[r["sentinel"]]) for r in cases])

    def sample(row):
        try:
            return provenance.inspect(row, datasets[row["source_archive"]], catalogue[row["landsat"]], auth)
        except (OSError, RequestException, StopIteration, ValueError) as failure:
            print(row["area"], row["day"], type(failure).__name__, flush=True)
            return {"area": row["area"], "day": row["day"], "actual_same_day_cross_source_visible_match": False,
                    "data_failure": type(failure).__name__, "detail": str(failure).split("?")[0][:350]}

    provenance.DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(sample, cases))
    counts = {a: sum(x["actual_same_day_cross_source_visible_match"] for x in receipts if x["area"] == a)
              for a in initial["regions"]}
    write_json(RECEIPT, {"cohort_sha256": checksum(PLAN), "visible_archive_matches": counts,
                         "target_red_or_nir_pixels_evaluated": 0, "dates": receipts})
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "corroborate"))
    args = parser.parse_args()
    {"register": register, "corroborate": corroborate}[args.action]()
