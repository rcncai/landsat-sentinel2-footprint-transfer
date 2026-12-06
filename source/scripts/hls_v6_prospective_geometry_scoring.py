"""Score the prospective geometry candidate and all registered same-input controls."""

import argparse
import json
from unittest.mock import patch

import pandas as pd

import hls_v6_area_external as area
import hls_v6_area_pan_common_gain as common
import hls_v6_area_pan_scope as scope
import hls_v6_area_pan_sparse as sparse
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_blend_external as route
import hls_v6_paired_native_statistics as paired
import hls_v6_pareto_statistics as rules
from hls_v5_products import checksum
from hls_v6_area_prospective_plan import OUT as PLAN
from hls_v6_blend_portable import representative_dates
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import ROOT
from hls_v6_pareto_case import NIRV_STATISTIC
from scientific_replay import verify_source


MEASURES = ("red_mae", "nir_mae", "ndvi_mae", NIRV_STATISTIC)


def merge_scores(target, source):
    for a, b in zip(target["overlap_folds"], source["overlap_folds"], strict=True):
        if (a["quadrant"], a["n"]) != (b["quadrant"], b["n"]):
            raise ValueError("The candidate and control must score the same quadrant and receiver pixels")
        family, additions = (r["limited_donor_scores"]["32"] for r in (a, b))
        for name in family.keys() & additions.keys():
            area.recompare(family[name], additions[name])
        family.update(additions)


def evaluate(case, alignment, spectra, identity, plan):
    directions = alignment["directions"]
    row = area.evaluate(case, directions, spectra, identity)
    if not row["overlap_folds"]:
        return row
    physical = swir.evaluate(case, row, directions)
    merge_scores(row, physical)
    brightness = sparse.inspect(case, row, directions, alignment["pan"], alignment["green"],
                                additional_predictions=common.extend)
    merge_scores(row, brightness)
    support = scope.replay_scene(case, row, alignment, False)
    row["input_support_indicator"] = support["relative_discrepancy_scope_indicator"]
    row["high_discrepancy"] = row["input_support_indicator"] > plan["pan_photometric_input_trigger"]
    row["independent_swir2"] = [f["independent_swir2"] for f in physical["overlap_folds"]]
    names = {plan["candidate"], plan["baseline_official"], *plan["strongest_same_information_controls"]}
    for fold in row["overlap_folds"]:
        available = fold["limited_donor_scores"]["32"]
        if missing := names - available.keys():
            raise ValueError(f"Registered comparators are missing: {sorted(missing)}")
    return row


def summarize(rows, plan, extra_controls=()):
    controls = (*plan["strongest_same_information_controls"], *extra_controls)
    selected = {plan["candidate"], plan["baseline_official"], *controls}
    dates = rules.table(rows)
    for row in dates:
        row["scores"] = {k: v for k, v in row["scores"].items() if k in selected}
    with patch.multiple(paired, CANDIDATE=plan["candidate"], METRICS=MEASURES):
        total = paired.robust_summary(dates)
    counts = total.get("n_by_area", {})
    checks = {"min_independent_dates": all(counts.get(a, 0) >= plan["min_dates_per_region"] for a in plan["sites"])}
    if not dates:
        return {"checks": checks, "summary": total}

    means = total["mean_date_scores"]
    strongest = {m: min(controls, key=lambda name: means[name][m]) for m in MEASURES}
    effects = total["contrasts_to_primary_method"]

    def stable(result, margin=0.):
        return (result["average_by_area"].keys() == plan["sites"].keys()
                and min(result["average_by_area"].values()) > margin and rules.supported_gain(result, margin))

    official_ndvi = effects[plan["baseline_official"]]["ndvi_mae"]
    nir = effects[strongest["nir_mae"]]["nir_mae"]
    checks.update({
        "official_ndvi_gain": official_ndvi["gain_over_control"] >= plan["ndvi_gain_over_official"] and stable(official_ndvi),
        "nir_gain_against_strongest": stable(nir) and rules.nir_advantage(nir, len(dates), plan["nir_date_win_fraction"]),
        "ndvi_noninferiority_against_strongest": stable(effects[strongest["ndvi_mae"]]["ndvi_mae"], -plan["ndvi_noninferiority_margin"]),
        "same_day_nirv_gain_against_strongest": stable(effects[strongest[NIRV_STATISTIC]][NIRV_STATISTIC]),
        "original_20m_support_conserved": all(r["conserved_support"]["max_20m_recombined_mean_error"] <= 1e-7
                                             for r in rows if r["overlap_folds"]),
    })
    return {"checks": checks, "strongest_per_metric": strongest, "summary": total}


def replay_archive():
    plan = json.loads(PLAN.read_bytes())
    with area.alternate_paths():
        _, optical, geometry = route.cases()
    earlier = json.loads(area.OUT.read_bytes())
    verify_source(area.LOCK, earlier["freeze_sha256"])
    historical = {(r["area"], r["day"]): r for r in json.loads(swir.OUT.read_bytes())["records"]}
    spectra = pd.read_csv(route.REFERENCE)
    verified, rows = 0, []
    for saved in representative_dates(earlier).values():
        key = saved["site"], saved["day"]
        tag = ":".join(key)
        case, pan, green = optical[key], geometry["source_crops"][tag], geometry["green"][tag]
        sources = (*with_asset_receipts(case), *pan.values(), green)
        for source in sources:
            verify_source(ROOT / source["path"], source["sha256"])
        verified += len(sources)
        measured = route.original_displacement(case, green, pan)
        area.recompare(measured, geometry["measured"][tag])
        alignment = {"directions": measured, "green": green, "pan": pan}
        identity = {name: saved[name] for name in ("area", "site", "day")}
        measured_row = evaluate(case, alignment, spectra, identity, plan)
        stored = swir.evaluate(case, saved, measured)
        area.recompare(stored, historical[key])
        merge_scores(measured_row, saved)
        merge_scores(measured_row, historical[key])
        rows.append(measured_row)
    if len(rows) != 2 or any(not r["overlap_folds"] for r in rows):
        raise ValueError("Two real archived scenes are required for replay")
    panel = summarize(rows, plan | {"sites": {r["area"]: [] for r in rows}})
    print(json.dumps({"scope": "previously scored archival scenes only", "plan_sha256": checksum(PLAN),
                      "n_raw_receipts_verified": verified, "n_registered_controls": len(plan["strongest_same_information_controls"]),
                      "n_verified_archive_quadrants": sum(len(r["overlap_folds"]) for r in rows),
                      "archived_dates": [[r["area"], r["day"]] for r in rows],
                      "archive_strongest_per_metric": panel["strongest_per_metric"]}, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("replay-archive",))
    cli.parse_args()
    replay_archive()
