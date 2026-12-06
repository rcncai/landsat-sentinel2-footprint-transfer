"""Recompute the new geometry comparisons and original formal results from a review archive."""

from contextlib import redirect_stdout
from io import StringIO
import json

import hls_v6_area_average_attribution as factor
import hls_v6_area_external as area
import hls_v6_area_geometry_temporal as temporal
import hls_v6_area_mechanism_portable as prior
import hls_v6_area_shared_edges as shared
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_blend_external as route
from hls_v6_blend_portable import representative_dates
from scientific_replay import verify_source


def replay_geometry():
    datasets = {}
    for module, data_path in ((factor, "records"), (swir, "records"), (shared, "observations")):
        results = json.loads(module.OUT.read_bytes())
        original = results[data_path]
        datasets[module] = {(r["area"],r["day"]):r for r in original}
        paired = "original_panels" if module is swir else "full_open_panels"
        calculate = module.summarize if module is not swir else module.summary
        area.recompare(results[paired],calculate(original))
    with area.alternate_paths():
        _, optical, geom = route.cases()
    panel = json.loads(area.OUT.read_bytes())
    verify_source(area.LOCK, panel["freeze_sha256"])
    n = 0
    for row in representative_dates(panel).values():
        key = row["site"],row["day"]
        frame, directions = optical[key], geom["measured"][":".join(key)]
        for module, samples in datasets.items():
            actual = module.evaluate(frame,row,directions)
            expected = samples[row["area"],row["day"]]
            area.recompare(expected, actual)
        n += 1
    if n != 2:
        raise ValueError("Two independent raw geometry examples are required")
    return {"raw_geometry_scenes_replayed":n,
            "all_date_attribution_reaggregated":len(datasets[factor]),
            "all_date_swir_cross_band_reaggregated":len(datasets[swir]),
            "all_date_shared_edge_reaggregated":len(datasets[shared])}


def run():
    captured = StringIO()
    with redirect_stdout(captured):
        prior.run()
    result = json.loads(captured.getvalue())
    timed = json.loads(temporal.OUT.read_bytes())
    recorded = timed["scored_intervals"]
    area.recompare(timed["paired"], temporal.summarize(recorded))
    if len(recorded)!=19 or sum(r["matched_90m_cells"] for r in recorded)!=7878:
        raise ValueError("The new temporal evidence must use the original 19 intervals")
    print(json.dumps(result | replay_geometry() | {"local_geometry_temporal_intervals_recomputed":len(recorded)}), flush=True)


if __name__ == "__main__":
    run()
