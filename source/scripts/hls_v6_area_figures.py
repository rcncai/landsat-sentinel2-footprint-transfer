"""Render actual 30 m NIRv and paired comparisons from the two area test regions."""

import json
from unittest.mock import patch

import hls_v6_area_external as area
import hls_v6_blend_figures as core

MAP = core.FIGURES / "area_external_nirv_products.png"
EFFECTS = core.FIGURES / "area_external_paired_effects.png"
REGIONS = {"hokkaido_tokachi": "Tokachi, Hokkaido", "sacramento_valley": "Sacramento Valley"}


def run():
    core.FIGURES.mkdir(parents=True, exist_ok=True)
    with patch.multiple(core, study=area, MAP=MAP, EFFECTS=EFFECTS, REGIONS=REGIONS):
        core.write_effects(json.loads(area.OUT.read_bytes()))
        core.write_maps(json.loads(area.REPLAY.read_bytes()))


if __name__=="__main__":
    run()
