"""Emit independent 30 m example products from the largest common-support date in each region."""

import json
from unittest.mock import patch

import numpy as np

import hls_v6_area_external as area
import hls_v6_area_pan_mechanism_figures as figure
import hls_v6_area_pan_registered as panel
import hls_v6_area_pan_scope as scope
import hls_v6_blend_external as route
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, write_json
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_PRODUCTS.json"
MAPS = RESULTS / "pan_brightness_external_products"
FIGURE = RESULTS / "figures" / "area_pan_mechanism_independent.png"
NAMES = {"po_valley_vercelli": "Vercelli", "manitoba_red_river": "Manitoba"}


def run():
    with panel.settings(), area.alternate_paths():
        fixed, cases, geometry = route.cases()
    scored = json.loads(panel.OUT.read_bytes())
    verify_source(panel.LOCK, scored["freeze_sha256"])
    result = []
    for region in fixed["sites"]:
        available = [r for r in scored["dates"] if r["area"] == region and r["overlap_folds"]]
        if not available:
            continue
        row = max(available, key=lambda r: (sum(v["n"] for v in r["overlap_folds"]), r["day"]))
        key = (region, row["day"])
        tag = ":".join(key)
        setup = {"directions": geometry["measured"][tag], "pan": geometry["source_crops"][tag],
                 "green": geometry["green"][tag]}
        with patch.object(scope, "MAPS", MAPS):
            product = scope.replay_scene(cases[key], row, setup, True)
        np.testing.assert_allclose(product["relative_discrepancy_scope_indicator"], row["input_support_indicator"],
                                   atol=1e-12, rtol=0)
        for emitted, scored_fold in zip(product["folds"], row["overlap_folds"], strict=True):
            expected = scored_fold["limited_donor_scores"]["32"]
            area.recompare({k: expected[k] for k in emitted["scores"]}, emitted["scores"])
        result.append(product)
    output = {"freeze_sha256": checksum(panel.LOCK), "selection": "maximum common scored receiving support per region",
              "rows": result}
    if result:
        with patch.object(figure, "NAMES", NAMES):
            figure.maps(output, FIGURE, "Representative dates with the most shared valid pixels")
    write_json(OUT, output)
    print([(r["area"], r["day"], r["n"]) for r in result], flush=True)


if __name__ == "__main__":
    run()
