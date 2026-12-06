"""Screen one clear-season North American backup using only published metadata."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import hls_v6_blend_future_panel as panel
import hls_v6_blend_level1_screen as level1
import hls_v6_esri_pan_source as esri
from hls_v6_inputs import RESULTS, write_json

REGION = "sacramento_valley"
CENTER = (-121.76, 38.76)
SCREEN = RESULTS / "PAN_AREA_CALIFORNIA_ANGLE_SCREEN.json"
IDENTITIES = RESULTS / "PAN_AREA_CALIFORNIA_LEVEL1_METADATA.json"
PAN = RESULTS / "PAN_AREA_CALIFORNIA_ESRI_CATALOGUE.json"


def run():
    with patch.multiple(panel, AREAS={REGION: CENTER}, YEARS=(2021, 2022, 2023, 2024), OUT=SCREEN):
        panel.run()
    source = json.loads(SCREEN.read_bytes())
    tasks = [(REGION, CENTER, r) for r in source["qualified_without_pan_pixels"][REGION]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(level1.catalogue,tasks))
    write_json(IDENTITIES, {"scope": "metadata/angle only", "hls_angular_qualification":source["entry_count"],
                           "level1_catalogue_candidates":rows})
    with patch.multiple(esri, LEVEL1=IDENTITIES, INDEX=PAN):
        esri.index()


if __name__=="__main__":
    run()
