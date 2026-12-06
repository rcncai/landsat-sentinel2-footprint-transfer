"""Apply the prespecified paired multi-objective decision to independent dates."""

from statistics import fmean, median
from unittest.mock import patch

import hls_v6_paired_native_statistics as old
from hls_v6_pan_sparse_transfer import PROPOSED
from hls_v6_pan_simple_validation import OPERATION as DIRECT
from hls_v6_pareto_case import NIRV_STATISTIC


NIR = "nir_mae"
NDVI = "ndvi_mae"
NO_SHIFT = "unshifted_native_pooled"
REVERSE = "same_magnitude_opposite_direction"
NDVI_MARGIN = .002


def table(records):
    with patch.object(old, "METRICS", old.METRICS+(NIRV_STATISTIC,)):
        return old.date_table(records, 32)


def summarize(dates):
    with patch.multiple(old, CANDIDATE=PROPOSED, METRICS=old.METRICS+(NIRV_STATISTIC,)):
        return old.robust_summary(dates)


def supported_gain(effect, floor=0.):
    return min(effect["paired_dates_preserving_areas_95pct"][0],
               effect["paired_equal_resampled_areas_and_dates_95pct"][0]) > floor


def nir_advantage(effect, dates, win_fraction):
    return (supported_gain(effect) and min(effect["average_by_area"].values()) > 0
            and effect["n_dates_won"]/dates >= win_fraction)


def swir_summary(rows):
    days = {}
    for r in rows:
        good = r.get("independent_swir_geometry", [])
        if not good:
            continue
        z, s, reverse = [fmean(v["zero_measured_reverse_gradient_correlation"][i] for v in good) for i in range(3)]
        days.setdefault(r["area"], []).append((z, s, reverse, sum(v["n_swir_edge_pixels"] for v in good)))
    return {a: {"dates": len(rows), "swir_edge_pixels": int(sum(r[3] for r in rows)),
                "gain_vs_zero": fmean(r[1]-r[0] for r in rows), "gain_vs_reverse": fmean(r[1]-r[2] for r in rows),
                "dates_gain_vs_zero": sum(r[1]>r[0] for r in rows), "dates_gain_vs_reverse": sum(r[1]>r[2] for r in rows)}
            for a, rows in days.items()}


def heterogeneity(rows):
    available = [r for r in rows if r["overlap_folds"] and
                 r.get("conserved_support", {}).get("median_abs_20m_b8a_difference") is not None]
    if not available:
        return {}
    cut = median(r["conserved_support"]["median_abs_20m_b8a_difference"] for r in available)
    split = {"at_or_below_median": [], "above_median": []}
    for r in available:
        key = "at_or_below_median" if r["conserved_support"]["median_abs_20m_b8a_difference"]<=cut else "above_median"
        split[key].append(r)
    return {"observed_20m_b8a_median_neighbor_difference_cut": cut,
            "development_free_conditioning": {a: {"dates": len(v),
               "gain_in_nir_against_direct": fmean(d["scores"][DIRECT][NIR]-d["scores"][PROPOSED][NIR] for d in table(v)),
               "mean_b08_b8a_neighbor_correlation": fmean(r["conserved_support"]["b08_b8a_adjacent_difference_correlation"] for r in v),
               "dates_by_area": {g: sum(r["area"]==g for r in v) for g in sorted({r["area"] for r in v})}}
               for a, v in split.items() if v}}


def decide(records, lock):
    dates = table(records)
    locations = sorted(set(lock["group_by_site"].values()))
    regions = {k: summarize([r for r in dates if r["area"] == k]) for k in locations}
    summary = summarize(dates)
    grade = {"min_independent_dates": all(s["n_dates"] >= lock["min_dates_per_region"] for s in regions.values())}
    if not dates or not all(s["n_dates"] for s in regions.values()):
        return {"checks": grade, "summary": summary, "regions": regions}

    source = summary["mean_date_scores"]
    controls = lock["same_information_controls"]
    best = {m: min(controls, key=lambda k: source[k][m]) for m in (NDVI, NIR, NIRV_STATISTIC)}
    contrasts = summary["contrasts_to_primary_method"]
    benefit = contrasts["official"][NDVI]
    interest = [contrasts[m][NIR] for m in (DIRECT, best[NIR])]
    evidence = [r["conserved_support"] for r in records if r.get("overlap_folds")]
    geospatial_checks = swir_summary([r for r in records if r.get("overlap_folds")])
    issued_checks = [r for r in records if r.get("overlap_folds")]
    grade.update({
        "official_ndvi_gain_and_two_regions": benefit["gain_over_control"]>=lock["ndvi_gain_over_official"]
            and min(benefit["average_by_area"].values())>0 and benefit["paired_dates_preserving_areas_95pct"][0]>0,
        "reproducible_narrow_nir_gain_vs_direct": nir_advantage(interest[0], len(dates), lock["nir_win_fraction"]),
        "reproducible_narrow_nir_gain_vs_best_same_input": nir_advantage(interest[1], len(dates), lock["nir_win_fraction"]),
        "ndvi_noninferior_to_the_best_same_input": supported_gain(contrasts[best[NDVI]][NDVI], -lock["noninferiority_margin"])
            and min(contrasts[best[NDVI]][NDVI]["average_by_area"].values())>-lock["noninferiority_margin"],
        "all_emitted_native_supports_conserved": len(evidence)==len(issued_checks) and all(
            s["max_20m_recombined_mean_error"]<=1e-7 and s["actual_10m_subpixels"]==4*s["complete_20m_footprints"] for s in evidence),
        "measured_pan_beats_no_shift_and_reverse_in_both_areas": all(
            min(contrasts[m][NDVI]["average_by_area"].values())>0 for m in (NO_SHIFT, REVERSE)),
        "independent_swir_edge_orientation_support": all(
            geospatial_checks.get(k, {}).get("gain_vs_reverse", 0.)>0 for k in locations),
        "positive_nirv_against_official_and_same_info": all(
            min(contrasts[m][NIRV_STATISTIC]["average_by_area"].values())>0
            and contrasts[m][NIRV_STATISTIC]["paired_dates_preserving_areas_95pct"][0]>0
            for m in ("official", best[NIRV_STATISTIC])),
    })
    return {"checks": grade, "summary": summary, "regions": regions, "strongest_same_information_by_metric": best,
            "complete_20m_footprints": sum(s["complete_20m_footprints"] for s in evidence),
            "maximum_conserved_mean_error": max(s["max_20m_recombined_mean_error"] for s in evidence),
            "withheld_swir_features": geospatial_checks, "groups_by_observed_heterogeneity": heterogeneity(records)}
