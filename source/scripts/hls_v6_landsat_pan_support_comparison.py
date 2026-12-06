"""Recompute the single PAN support contrast in the Landsat 8 and 9 product panels."""

from statistics import fmean
from unittest.mock import patch

import hls_v6_landsat8_c1_prospective_trial as trial
import hls_v6_sedoo_pan_resolution_attribution as scale
from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
from scientific_replay import verify_source


OUT = trial.inputs.BASE / "TWO_LANDSAT_PLATFORMS_MATCHED_PAN_PRODUCTS.json"
SCORER = trial.PRIOR.scorer
SWITCH = trial.PRIOR.temporal
MATCHED = scale.MATCHED
RAW = scale.RAW
MINIMUM = {MATCHED, RAW, scale.ZERO, "official", "whole_area_equal_mean_swir1_visible_displacement"}
GEOMETRY_CONTROLS = (MATCHED, "whole_area_visible_30m_displacement", "whole_area_swir1_displacement",
                     "whole_area_equal_mean_swir1_visible_displacement")


def paired(rows, metrics, retained):
    common = set.intersection(*(set(row["scores"]) for row in rows))
    if not retained <= common:
        raise ValueError("A shared comparison method was lost")
    comparable = [row | {"scores": {name: row["scores"][name] for name in sorted(retained)}} for row in rows]
    with patch.multiple(SCORER.paired, CANDIDATE=MATCHED, METRICS=metrics):
        return SCORER.paired.robust_summary(comparable)


def complete_earlier_controls(frozen, addition, key):
    published = {key(row): row for row in frozen}
    if len(published) != len(frozen) or published.keys() != {key(row) for row in addition} or len(frozen) != len(addition):
        raise ValueError("The earlier physical comparison changed the date coverage")
    combined = []
    for row in addition:
        original = published[key(row)]
        if any(row["scores"][k] != original["scores"][k] for k in row["scores"].keys() & original["scores"].keys()):
            raise ValueError("An earlier disclosed method changed after adding the physical comparison")
        combined.append(row | {"scores": original["scores"] | row["scores"]})
    return combined


def reference_assisted_selection(rows, measure):
    means = {k: fmean(row["scores"][k][measure] for row in rows) for k in GEOMETRY_CONTROLS}
    strongest = min(means, key=means.get)
    gains = [(row["area"], row["scores"][strongest][measure] - min(row["scores"][k][measure] for k in means)) for row in rows]
    areas = dict.fromkeys(area for area, _ in gains)
    return {"scope": "reference-aided choice among four existing estimates for an entire date or interval",
            "n": len(rows), "mean_mae_by_fixed_method": means, "best_fixed": strongest,
            "upper_limit_on_mean_gain_by_selection": fmean(v for _, v in gains),
            "positive_by_area": {a: fmean(v for area, v in gains if a == area) for a in areas},
            "n_possible_better_choices": sum(v > 0 for _, v in gains)}


def run():
    old, new = map(trial.inputs.read, (scale.OUT, trial.OUT))
    plan = trial.inputs.verified_plan()
    verify_source(trial.inputs.PLAN, new["freeze_sha256"])
    verify_source(trial.inputs.SCORE_LOCK, new["scoring_receipt_sha256"])
    verify_source(trial.PRIOR.OUT, old["frozen_product_results_sha256"])
    verify_source(trial.PRIOR.geometry.OUT, old["pre-product_geometry_sha256"])
    historical = trial.inputs.read(trial.PRIOR.OUT)
    if not {RAW, MATCHED} <= set(plan["strongest_same_information_controls"]):
        raise ValueError("The physical contrast was missing from the prospective plan")
    if any({RAW, MATCHED}.intersection(row["alternative_displacement_fallbacks"]) for row in new["dates"]):
        raise ValueError("The prospective support comparison requires every real observed displacement")
    if {r["area"] for r in old["dates"]} & {r["area"] for r in new["dates"]}:
        raise ValueError("The product panels must have independent regions")

    preexisting = SCORER.rules.table(old["dates"])
    prospective = SCORER.rules.table(new["dates"])
    for earlier, reused in zip(historical["dates"], old["dates"], strict=True):
        for first, second in zip(earlier["overlap_folds"], reused["overlap_folds"], strict=True):
            if (first["quadrant"], first["n"]) != (second["quadrant"], second["n"]):
                raise ValueError("The scored overlap of the earlier comparison changed")
    joined_spatial = complete_earlier_controls(SCORER.rules.table(historical["dates"]), preexisting,
                                               lambda row: (row["area"], row["day"]))
    joined_temporal = complete_earlier_controls(historical["intervals"], old["intervals"],
                                                lambda row: (row["area"], *row["dates"], row["n_90m_cells"]))
    spatial_retained = set(new["same_day"]["summary"]["mean_date_scores"])
    temporal_retained = set(new["actual_nirv_switch"]["mean_date_scores"])
    full_new = paired(new["intervals"], SWITCH.METRICS, temporal_retained)
    total = full_new["mean_date_scores"]
    next_switch = min((n for n in total if n not in {MATCHED, "official"}), key=lambda n: total[n]["mae"])
    result = {
        "scope": "matched PAN source-observation support at fixed product operator; earlier panel after-disclosure, new contrast before optical scores",
        "inputs_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in (scale.OUT, trial.PRIOR.OUT, trial.OUT, trial.inputs.PLAN)},
        "matched": MATCHED, "direct": RAW,
        "prospective_secondary_comparison": {
            "same_day": paired(prospective, SCORER.MEASURES, spatial_retained),
            "actual_nirv_switch": full_new,
            "closest_other_switch_method": next_switch,
            "lowest_switch_mae_in_registered_set": MATCHED == min(total, key=lambda n: total[n]["mae"]),
            "switch_method_count": len(total),
        },
        "across_both_panels": {
            "same_day": paired(preexisting + prospective, SCORER.MEASURES, MINIMUM),
            "actual_nirv_switch": paired(old["intervals"] + new["intervals"], SWITCH.METRICS, MINIMUM),
        },
        "diagnostic_gain_limit_for_recombining_existing_geometry_methods": {
            "same_day_narrow_nir": reference_assisted_selection(joined_spatial + prospective, "nir_mae"),
            "actual_switch_nirv_change": reference_assisted_selection(joined_temporal + new["intervals"], "mae"),
        },
    }
    write_json(OUT, result)
    for part in ("same_day", "actual_nirv_switch"):
        combined = result["across_both_panels"][part]
        print(part, combined["n_dates"], combined["contrasts_to_primary_method"][RAW], flush=True)


if __name__ == "__main__":
    run()
