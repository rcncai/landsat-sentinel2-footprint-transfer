"""Check public coverage for a prospective HLS brightness audit without opening labels."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import hls_v6_area_external as study
import hls_v6_blend_external as established
import hls_v6_blend_future_panel as screening
import hls_v6_blend_level1_screen as source
import hls_v6_esri_pan_source as pan
import hls_v6_external_geometry_screen as geometry
from hls_v6_inputs import RESULTS, write_json


CENTERS = {"po_valley_vercelli": (8.38, 45.33), "ohio_maumee_plain": (-83.99, 41.42)}
YEARS = (2020, 2021, 2022, 2023, 2024, 2025)
ANGLES = RESULTS / "PAN_AREA_BRIGHTNESS_ANGLE_FEASIBILITY.json"
PAN_IDENTITY = RESULTS / "PAN_AREA_BRIGHTNESS_LEVEL1_FEASIBILITY.json"
PAN_PROVIDER = RESULTS / "PAN_AREA_BRIGHTNESS_PROVIDER_FEASIBILITY.json"
OUT = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_FEASIBILITY.json"


def known_centers():
    centers = established.prior_centers()
    for path in (established.LOCK, study.LOCK, RESULTS / "PARETO_INDEPENDENT_FREEZE.json"):
        centers.update(json.loads(path.read_bytes())["centers"])
    return centers


def run():
    legacy = known_centers()
    distance = {
        region: min((established.GEODESIC.inv(*center, *other)[2] / 1000, key)
                    for key, other in legacy.items())
        for region, center in CENTERS.items()
    }
    if min(item[0] for item in distance.values()) < 150:
        raise ValueError("New regions are too close to a previously opened window")
    if not ANGLES.exists():
        with patch.multiple(screening, AREAS=CENTERS, YEARS=YEARS, OUT=ANGLES):
            with patch.object(geometry, "MAX_DATES", 60):
                screening.run()
    census = json.loads(ANGLES.read_bytes())
    if not PAN_IDENTITY.exists():
        tasks = [(region, CENTERS[region], row)
                 for region, rows in census["qualified_without_pan_pixels"].items() for row in rows]
        with ThreadPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(source.catalogue, tasks))
        write_json(PAN_IDENTITY, {"scope": "scene identity and metadata only",
                                  "hls_angular_qualification": census["entry_count"],
                                  "level1_catalogue_candidates": rows})
    if not PAN_PROVIDER.exists():
        with patch.multiple(pan, LEVEL1=PAN_IDENTITY, INDEX=PAN_PROVIDER):
            pan.index()
    provider = json.loads(PAN_PROVIDER.read_bytes())
    manitoba = json.loads((RESULTS / "PAN_AREA_ESRI_CATALOGUE.json").read_bytes())
    ready = {
        region: [row["day"] for row in provider["dates"]
                 if row["area"] == region and row["pan_record"]["LANDSAT_PRODUCT_ID"].endswith("_T1")]
        for region in CENTERS
    }
    ready["manitoba_red_river"] = [row["day"] for row in manitoba["dates"] if row["area"] == "manitoba_red_river"
                                   and row["pan_record"]["LANDSAT_PRODUCT_ID"].endswith("_T1")]
    result = {"state": "metadata_only_no_target_optical_reads", "centers": CENTERS, "nomination_years": YEARS,
              "nearest_opened_region_km_and_identity": distance, "angle_qualified": census["entry_count"],
              "exact_tier1_pan_source_dates": ready, "exact_tier1_pan_source_counts": {k: len(v) for k, v in ready.items()},
              "note": "Dates are available candidates. Their quality coverage and eligible optical products remain unverified."}
    write_json(OUT, result)
    print(json.dumps(result["exact_tier1_pan_source_counts"]), flush=True)


if __name__ == "__main__":
    run()
