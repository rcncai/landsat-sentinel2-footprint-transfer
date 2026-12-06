"""Qualify 2026 HLS dates without opening target optical pixels."""

from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch

import hls_v6_area_pan_panel as candidates
import hls_v6_area_temporal_coverage as original
import hls_v6_blend_future_panel as screening
import hls_v6_external_geometry_screen as angles
from hls_v5_products import checksum, credentials
from hls_v6_inputs import RESULTS, ROOT, write_json


AREAS = original.CENTERS | {"ohio_maumee_plain": candidates.CENTERS["ohio_maumee_plain"]}
ANGLE_INDEX = RESULTS / "PAN_AREA_2026_HLS_ANGLE_QUALIFICATION.json"
OUT = RESULTS / "PAN_AREA_2026_HLS_GEOMETRY_QUALIFICATION.json"


def run():
    if not ANGLE_INDEX.is_file():
        with patch.multiple(screening, AREAS=AREAS, YEARS=(2026,), OUT=ANGLE_INDEX):
            with patch.object(angles, "MAX_DATES", 60):
                screening.run()
    screening_result = json.loads(ANGLE_INDEX.read_bytes())
    catalogue = {}
    for path in screening_result["hls_sources"]:
        catalogue.update((row["id"],row) for row in json.loads((ROOT/path).read_bytes())["records"])
    entries = [(area, row, catalogue[row["landsat"]], catalogue[row["sentinel"]])
               for area, dates in screening_result["qualified_without_pan_pixels"].items() for row in dates]
    rows = []
    if entries:
        tokens = credentials([(row["day"],row["nominated_gap_minutes"],l30,s30) for _,row,l30,s30 in entries])
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(original.stable_source,area,row,l30,tokens) for area,row,l30,_ in entries]
            rows = [job.result() for job in jobs]
    existing = json.loads(original.LANDSAT_INDEX.read_bytes())["level1_catalogue_candidates"]
    ohio = json.loads(candidates.PAN_IDENTITY.read_bytes())["level1_catalogue_candidates"]
    original_rows = existing+[row for row in ohio if row["area"]=="ohio_maumee_plain"]
    outputs = {}
    for area in AREAS:
        prior = [r for r in original_rows if r["level1_candidates"] and r["area"]==area]
        extension = [r for r in rows if r["level1_candidates"] and r["area"]==area]
        list_with_more_dates = [r["day"] for r in prior+extension]
        outputs[area] = {"angles_2026_qualified":screening_result["entry_count"][area],
                         "dates_with_exact_prior_tier1_header":len(prior),
                         "dates_with_exact_2026_tier1_header":len(extension),
                         "possible_nonoverlapping_intervals":original.chronological(list_with_more_dates),
                         "exact_2026_tier1_scenes":{r["day"]:r["level1_candidates"][0]["level1_scene"] for r in extension}}
        print(area,outputs[area],flush=True)
    write_json(OUT,{"scope":"location and viewing-angle screening plus source headers only; no held reflectance opened",
                    "qualifies_actual_pan_pixels":False,"source_angle_inventory_sha256":checksum(ANGLE_INDEX),
                    "overall":outputs, "source_checks":rows})


if __name__=="__main__":
    run()
