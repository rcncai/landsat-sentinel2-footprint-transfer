"""Acquire only native visible and quality companions for the unopened geometry comparison."""

import json
from unittest.mock import patch

import hls_v6_area_native_multispectral_geometry as native
import hls_v6_prospective_geometry_execution as execution
import hls_v6_prospective_hls_receipt_audit as audit
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import verify_source


EXT = R6 / "prospective_native_visible_geometry"
LANDSAT = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_VISIBLE_ASSETS.json"
OUT = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_VISIBLE_INPUTS.json"


def run():
    with execution.paths():
        fixed = execution.route.lock()
    verified = json.loads(audit.OUT.read_bytes())
    verify_source(execution.HLS, verified["optical_receipt_sha256"])
    inputs = {(r["area"], r["day"]): r for r in json.loads(execution.HLS.read_bytes())["dates"] if r["status"] == "ok"}
    for key, case in inputs.items():
        planned = next(r for r in fixed["sites"][key[0]] if r["day"] == key[1])
        execution.verify_landsat_identity(case, planned["landsat_level1_scene"])
    rows = [r | {"site": r["area"]} for r in inputs.values()]
    with patch.multiple(native, DATA=EXT, INPUTS=LANDSAT), patch.multiple(native.historical, EXT=execution.EXT, LOCK=execution.LOCK):
        native.collect(fixed, inputs, rows)
    receipt = json.loads(LANDSAT.read_bytes())
    green = execution.route.acquire_green(rows, execution.EXT)
    counts = {a: 0 for a in fixed["sites"]}
    complete = []
    for row in receipt["records"]:
        tag = f"{row['area']}:{row['day']}"
        if tag in green and all(v["status"] == "ok" for v in row["layers"]):
            verify_source(ROOT/green[tag]["path"], green[tag]["sha256"])
            counts[row["area"]] += 1
            complete.append([row["area"], row["day"]])
    write_json(OUT, {"exact_preserved_plan_sha256": fixed["fixed_scene_plan_sha256"], "landsat_visible_and_qa_sha256": checksum(LANDSAT),
                     "purpose": "native 30 m red and green geometry control fixed before any new prediction errors are computed",
                     "complete_native_visible_scenes": counts, "exact_complete_dates": complete,
                     "native_sentinel_green": green, "candidate_scores_computed": 0})
    print(counts, flush=True)


if __name__ == "__main__":
    run()
