"""Recompute the full physical area arm and its three controlled interventions on disclosed dates."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np

import hls_v6_area_average_attribution as factorial
import hls_v6_area_external as historical
import hls_v6_blend_area_footprint as footprint
import hls_v6_native_visible_product_validation as evaluated
import hls_v6_paired_native_statistics as paired
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_pareto_case import metrics
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_NATIVE_MECHANISM_REPLAY.json"
WHOLE = footprint.AREA_MEASURED
METHODS = ("official", WHOLE, *(f"factorial_state_{k}" for k in range(7)))


def assess_scene(case, row, shifts, eligibility):
    spatial, values, coordinates = [], [], []
    mask, qa_grid = eligibility
    for original, receiver, estimated, truth, frame in factorial.replay_products(case, row, shifts):
        if (frame[:2] != qa_grid[:2] or
                not evaluated.registration.same_projected_mapping(frame[2].to_wkt(), qa_grid[2])):
            raise ValueError("The initial qualification rasters use a different receiver grid")
        controls = {key: metrics(value, truth) for key, value in estimated.items()}
        historic = original["limited_donor_scores"]["32"]
        historical.recompare(controls[0], historic[footprint.AREA_NO_WARP])
        historical.recompare(controls[7], historic[WHOLE])
        spatial.append({"quadrant": original["quadrant"], "n": original["n"], "states": {str(k): c for k, c in controls.items()},
                        "factor_effects": factorial.partition(controls),
                        "difference_for_full_implementation": {m: controls[0][m]-controls[7][m] for m in factorial.SCORED}})
        row_indices, col_indices = np.where(receiver)
        x, y = frame[1]*(col_indices+.5, row_indices+.5)
        keep = mask[receiver]
        coordinates.append(np.floor(np.column_stack((x, y))/30).astype(np.int64)[keep])
        bands = (truth, estimated[0], estimated[7], *(estimated[k] for k in range(7)))
        values.append(np.column_stack([evaluated.temporal.nirv(b) for b in bands])[keep])
    xy = np.concatenate(coordinates)
    cells = xy[:, 0]*1_000_000+xy[:, 1]
    if len(set(cells)) != len(cells):
        raise ValueError("Held-out 30 m receivers overlap within a date")
    return spatial, {"keys": cells, "coordinates": xy, "values": np.concatenate(values), "crs": frame[2].to_wkt()}


def run():
    report = json.loads(evaluated.OUT.read_bytes())
    signed = json.loads(evaluated.LOCK.read_bytes())
    verify_source(evaluated.LOCK, report["registration_sha256"])
    for name, expected in signed["files_sha256"].items():
        verify_source(ROOT/name, expected)
    plan = json.loads(evaluated.spatial.PLAN.read_bytes())
    alternatives = [plan["candidate"], *signed["native_input_primary_controls"]]
    promoted = plan | {"candidate": WHOLE, "strongest_same_information_controls": [v for v in alternatives if v != WHOLE]}
    side = evaluated.spatial.summarize(report["dates"], promoted)
    with patch.object(evaluated.temporal, "PRIOR_GATED", {}):
        change_summary = evaluated.temporal.summary(report["intervals"], promoted)
    cases, directions, masks, second_dates = ({(r["area"], r["day"]): r for r in v} for v in (
        json.loads(evaluated.execution.HLS.read_bytes())["dates"], json.loads(evaluated.visible.OUT.read_bytes())["dates"],
        json.loads(evaluated.registration.ANCHORS.read_bytes())["records"], json.loads(evaluated.endpoints.OUT.read_bytes())["dates"]))
    daily, fields = [], {}
    for row in report["dates"]:
        if row["overlap_folds"]:
            key = row["area"], row["day"]
            spatial, fields[key] = assess_scene(cases[key], row, directions[key]["fitted_visible_offsets"],
                                                evaluated.registration.anchor_support(masks[key]))
            daily.append({"area": key[0], "day": key[1], "folds": spatial})
            print(*key, len(spatial), flush=True)
    temporal_plan = promoted | {"strongest_same_information_controls": list(METHODS[2:])}
    periods = []
    with patch.object(evaluated.temporal, "PRIOR_GATED", {}):
        for row in report["intervals"]:
            region, anchor = row["area"], row["sentinel_day"]
            early = row["dates"][0] == anchor
            companion = second_dates[region, row["dates"][1 if early else 0]]
            reference = evaluated.reference.observation(companion["layers"], evaluated.registration.l30_support(
                {"layers": companion["quality_layers"]}))
            first, last = (fields[region, anchor], reference) if early else (reference, fields[region, anchor])
            result = evaluated.temporal.change(first, last, temporal_plan, sentinel_first=early, sentinel_last=not early)
            if (result["n_90m_cells"], result["n_30m_pixels"]) != (row["n_90m_cells"], row["n_30m_pixels"]):
                raise ValueError("The mechanistic comparison changed the frozen temporal support")
            for name, original in (("official", footprint.AREA_NO_WARP), (WHOLE, WHOLE)):
                evaluated.temporal.verify_scores(result["scores"][name], row["scores"][original])
            states = {k: result["scores"][f"factorial_state_{k}"] for k in range(7)} | {7: result["scores"][WHOLE]}
            average = _time_factors(states)
            periods.append({k: row[k] for k in ("area", "dates", "sentinel_day", "n_90m_cells")} |
                           {"factor_effects": average, "states": {str(k): c for k, c in states.items()}})
    factors = {metric: {name: fmean(fmean(f["factor_effects"][metric][name] for f in day["folds"]) for day in daily)
                        for name in factorial.FACTORS} for metric in factorial.SCORED}
    timed = {metric: {name: fmean(r["factor_effects"][metric][name] for r in periods)
                        for name in factorial.FACTORS} for metric in evaluated.temporal.METRICS}
    spatial_states = {str(k): {metric: fmean(fmean(f["states"][str(k)][metric] for f in day["folds"]) for day in daily)
                               for metric in factorial.SCORED} for k in range(8)}
    interval_states = {str(k): {metric: fmean(r["states"][str(k)][metric] for r in periods)
                                for metric in evaluated.temporal.METRICS} for k in range(8)}
    write_json(OUT, {"scope": "disclosed development evidence after the first native geometry trial",
                     "exact_source_trial_sha256": checksum(evaluated.OUT), "candidate_reanalysis": side,
                     "candidate_switch_reanalysis": change_summary, "factor_effects_same_day": factors,
                     "factor_effects_sensor_switch": timed, "same_day_state_means": spatial_states,
                     "interval_state_means": interval_states, "same_day_factor_replays": daily, "interval_factor_replays": periods})
    print(factors, timed, flush=True)


def _time_factors(states):
    # Marginal effects of all three switches sum exactly to the measured full-method improvement.
    from itertools import permutations

    result = {}
    for metric in evaluated.temporal.METRICS:
        gain = np.zeros(3)
        for ordering in permutations(range(3)):
            indexes = [0, 0]
            for factor in ordering:
                indexes[1] = indexes[0] | (1 << factor)
                gain[factor] += states[indexes[0]][metric]-states[indexes[1]][metric]
                indexes[0] = indexes[1]
        result[metric] = dict(zip(factorial.FACTORS, gain/6, strict=True))
        np.testing.assert_allclose(np.sum(gain/6), states[0][metric]-states[7][metric], rtol=0, atol=1e-13)
    return result


if __name__ == "__main__":
    run()
