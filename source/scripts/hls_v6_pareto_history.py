"""Recalculate the Pareto evidence without altering the old registered verdicts."""

import csv
import json

import hls_v6_pan_geographic_validation as original
import hls_v6_pan_simple_validation as direct
from hls_v6_inputs import RESULTS, write_json
from hls_v6_paired_native_statistics import METRICS, date_table
from hls_v6_pan_sparse_transfer import PROPOSED
from scientific_replay import verify_source


OUT = RESULTS / "PARETO_HISTORICAL_V6_RESULTS.json"
CSV = RESULTS / "PARETO_HISTORICAL_V6_MATRIX.csv"


def front(scores):
    criteria = METRICS[:3]
    return sorted(name for name, match in scores.items() if not any(
        other != name and all(value[m] <= match[m] for m in criteria)
        and any(value[m] < match[m] for m in criteria) for other, value in scores.items()))


def summarize(score_path, lock_path):
    data = json.loads(score_path.read_bytes())
    verify_source(lock_path, data["freeze_sha256"])
    pairs = date_table(data["all_frozen_dates"], 32)
    results = original.summarize(pairs, PROPOSED)
    regions = {k: original.summarize([v for v in pairs if v["area"] == k], PROPOSED) for k in data["sites"]}
    conserved_supports = [row["physical_conservation"] for row in data["all_frozen_dates"] if row.get("physical_conservation")]
    compared_supports = [row["physical_conservation"] for row in data["all_frozen_dates"] if row.get("overlap_folds")]
    return {
        "freeze_sha256": data["freeze_sha256"], "original_primary_method": data["operation"],
        "original_gate_state": data["state"], "original_primary_checks": data["primary_checks"],
        "new_role": "secondary within a previously disclosed panel",
        "primary_comparison_method": PROPOSED, "support_is_measured_at": "native 20 m pre-transfer intermediate",
        "support_cells_on_all_eligible_normalized_arrays": sum(x["actual_native_support_cells"] for x in conserved_supports),
        "support_cells_on_scored_dates": sum(x["actual_native_support_cells"] for x in compared_supports),
        "maximum_recombined_support_error": max(x["max_20m_recombination_error"] for x in conserved_supports),
        "summary": results, "regions": regions, "pareto_three_science_metrics": front(results["mean_date_scores"]),
    }


def run():
    trials = {"V6_original_PAN": summarize(original.OUT, original.REGISTRATION),
              "V6_direct_PAN": summarize(direct.OUT, direct.REGISTRATION)}
    write_json(OUT, trials)
    with CSV.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("trial", "method", *METRICS, "native_20m_radiometry_proof"))
        for cohort, report in trials.items():
            for method, value in report["summary"]["mean_date_scores"].items():
                writer.writerow((cohort, method, *(value[k] for k in METRICS),
                                 "verified for the conserved intermediate" if method in
                                 (PROPOSED, original.GUARDED, "unshifted_native_pooled", "native_no_pan_with_validated_residual")
                                 else "no conserved B8A intermediate claimed"))
    for key, report in trials.items():
        c = report["summary"]["contrasts_to_primary_method"][direct.OPERATION]
        print(key, report["summary"]["n_dates"], report["pareto_three_science_metrics"], c["ndvi_mae"], c["nir_mae"], flush=True)


if __name__ == "__main__":
    run()
