"""Bound the benefit of selecting between the two already evaluated native geometries."""

import json
from collections import defaultdict
from statistics import fmean

import hls_v6_blend_external as trial
from hls_v6_inputs import RESULTS, write_json
from hls_v6_support_blend_ablation import OUT as DEVELOPMENT


OUT = RESULTS / "PAN_BLEND_NATIVE_WARP_SELECTION_BOUND.json"
METRICS = ("red_mae", "nir_mae", "ndvi_mae", "nirv_mae")


def upper_bound(rows):
    result = {}
    for metric in METRICS:
        per_date = [
            [f["limited_donor_scores"]["32"][trial.NO_NATIVE_PAN][metric]
             - f["limited_donor_scores"]["32"][trial.CANDIDATE][metric] for f in r["overlap_folds"]]
            for r in rows
        ]
        daily = [max(0., fmean(f)) for f in per_date]
        spatial = [fmean(max(0., value) for value in f) for f in per_date]
        result[metric] = {"dates": len(per_date),
                          "oracle_per_date": {"mean_mae_reduction": fmean(daily),
                                              "number_with_positive_mae_reduction": sum(x > 0 for x in daily)},
                          "oracle_per_quadrant": {"mean_mae_reduction": fmean(spatial),
                                                  "number_with_positive_mae_reduction": sum(x > 0 for x in spatial)}}
    return result


def audit(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["overlap_folds"]:
            groups[r["area"]].append(r)
    return {"all": upper_bound([r for group in groups.values() for r in group]),
            "by_area": {name: upper_bound(group) for name, group in groups.items()}}


def run():
    latest = json.loads(trial.OUT.read_bytes())
    historical = json.loads(DEVELOPMENT.read_bytes())
    report = {
        "scope": "receiver-informed diagnostic only, which chooses between the archived fixed predictions",
        "source_freeze_sha256": latest["freeze_sha256"],
        "comparison": [trial.NO_NATIVE_PAN, trial.CANDIDATE],
        "historical_reopened_development": audit(historical["rows"]),
        "new_panel_after_unblinding": audit(latest["all_frozen_dates"]),
    }
    write_json(OUT, report)
    print(report["new_panel_after_unblinding"]["all"]["nir_mae"], flush=True)


if __name__ == "__main__":
    run()
