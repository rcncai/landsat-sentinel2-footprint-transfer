"""Replay the established local geometry with the existing input-only PAN illumination gate."""

import json
from unittest.mock import patch

import numpy as np

import hls_v6_area_geometry_temporal as local
import hls_v6_area_pan_common_gain as brightness
import hls_v6_area_pan_scope as scope
import hls_v6_area_temporal_headroom as archive
import hls_v6_area_temporal_pan_trigger as trigger
import hls_v6_paired_native_statistics as paired
import hls_v6_prospective_switch_scoring as temporal
from hls_v5_bandpass import ndvi
from hls_v5_products import checksum
from hls_v6_area_nirv_intervals import aggregate_intersection, values_change
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import metrics


OUT = RESULTS / "PAN_AREA_GEOMETRY_BRIGHTNESS_COMPOSITION.json"
METHOD = "local_geometry_with_triggered_shared_pan_illumination"
LOCAL = local.MODELS[-1]
MODES = {"both_sentinel": (True, True), "sentinel_to_landsat": (True, False), "landsat_to_sentinel": (False, True)}


def observations(keys, active, threshold):
    found, anchor_stats = {}, []
    for _, _, cases, aligned, rows in archive.panels():
        for row in rows:
            key = row["area"], row["day"]
            if key not in keys:
                continue
            source = row["site"], row["day"]
            tag = ":".join(source)
            case, directions = cases[source], aligned["measured"][tag]
            local_swir = local.scene(case, row, directions)
            truth, stored = local_swir["bands"][:, 0], local_swir["bands"][:, -1]
            combined = stored
            if key in active:
                setup = {"directions": directions, "pan": aligned["source_crops"][tag], "green": aligned["green"][tag]}
                base = archive.scene(case, row, directions)
                raw = trigger.transfer(case, row, setup, active[key], base)[brightness.RAW]
                order = np.searchsorted(base["keys"], local_swir["keys"])
                np.testing.assert_array_equal(base["keys"][order], local_swir["keys"])
                np.testing.assert_array_equal(base["bands"][order, 0], truth)
                gain = raw["bands"][order, 2, 1]/base["bands"][order, 2, 1]
                combined = brightness.preserve_ratio(stored, np.clip(gain*stored[:, 1], .00005, 1.))
                np.testing.assert_allclose(ndvi(*stored.T), ndvi(*combined.T), rtol=0, atol=2e-12)
                anchor_stats.append({"area": key[0], "day": key[1], "held_pixels": len(truth),
                                     "mean_achromatic_factor": float(gain.mean()),
                                     "observed_threshold_exceedance": active[key]["relative_discrepancy_scope_indicator"]-threshold,
                                     "local_geometry": metrics(stored, truth), "composed": metrics(combined, truth)})
            found[key] = {"keys": local_swir["keys"], "coordinates": local_swir["xy"], "crs": local_swir["crs"],
                          "values": np.column_stack([value[:, 1]*ndvi(*value.T) for value in (truth, stored, combined)])}
    if found.keys() != keys:
        raise ValueError("A real endpoint from the three triggered intervals is missing")
    return found, anchor_stats


def run():
    scores = json.loads(temporal.REPLAY.read_bytes())["intervals"]
    witness = json.loads(scope.OUT.read_bytes())
    threshold = witness["prior_hls_nominal_relative_difference"]
    for_scene = {(r["area"], r["day"]): r for r in witness["rows"] if r["relative_discrepancy_scope_indicator"] > threshold}
    affected = [(r["area"], *r["dates"]) for r in scores["both_sentinel"] if any((r["area"], d) in for_scene for d in r["dates"])]
    records, report = observations({(a, d) for a, start, end in affected for d in (start, end)}, for_scene, threshold)
    for mode, (use_first, use_last) in MODES.items():
        for row in scores[mode]:
            group = (row["area"], *row["dates"])
            measured = row["scores"][LOCAL]
            if group in affected:
                before, after = (records[group[0], d] for d in group[1:])
                a, b, n = aggregate_intersection(before, after)
                if (len(a), n) != (row["n_90m_cells"], row["n_30m_pixels"]):
                    raise ValueError("Composing brightness changed the 90 m reference support")
                observed = b[:, 0] - a[:, 0]
                temporal.verify_scores(values_change(b[:, int(use_last)]-a[:, int(use_first)], observed), measured)
                measured = values_change(b[:, 2*use_last]-a[:, 2*use_first], observed)
            row["scores"][METHOD] = measured
    for row, a, b in zip(scores["equal_switch_direction"], scores["sentinel_to_landsat"], scores["landsat_to_sentinel"], strict=True):
        row["scores"][METHOD] = {k: .5*(a["scores"][METHOD][k]+b["scores"][METHOD][k]) for k in temporal.METRICS}
    with patch.multiple(paired, CANDIDATE=METHOD, METRICS=temporal.METRICS):
        summary = {name: paired.robust_summary(table) for name, table in scores.items()}
    write_json(OUT, {"scope": "post-disclosure combination of mechanisms on previously scored scenes",
                     "exact_prior_input_gate": threshold, "n_overlapping_development_intervals": len(affected),
                     "active_intervals": affected, "active_endpoint_reflectance": report,
                     "archived_strong_controls_sha256": checksum(temporal.REPLAY), "scores": summary})
    for name, result in summary.items():
        print(name, result["mean_date_scores"][METHOD], flush=True)


if __name__ == "__main__":
    run()
