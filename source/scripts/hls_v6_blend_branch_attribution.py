"""Separate the active coarse PAN and native B8A mechanisms after unblinding."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_blend_external as trial
import hls_v6_blend_product as issuance
import hls_v6_joint_sampling as native
import hls_v6_paired_native_statistics as stats
from hls_v6_atmosphere import prepared_alternative
from hls_v6_inputs import RESULTS, write_json
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table
from scientific_replay import compare_scientific_result


OUT = RESULTS/"PAN_BLEND_BRANCH_ATTRIBUTION.json"
NO_PAN = "only_coarse_branch_pan_removed"
REVERSE_PAN = "only_coarse_branch_pan_reversed"
NO_DETAIL = "only_native_b8a_detail_removed"
WARPED_WITH_DETAIL = "native_detail_with_warp_at_fixed_atmosphere"
WARPED_WITHOUT_DETAIL = "no_native_detail_with_warp_at_fixed_atmosphere"


def paired_scores(case, directions, row):
    raw, reference, grid, native_conserved, _, real, geom = issuance.prepare(case, directions)
    optical, _, alternative, _, _, _, camera = prepared_alternative(case["alternate"], case)
    alt = np.stack([alternative[band] for band in native.PRIMARY], axis=-1)
    unswitched = alt - raw
    assets = {b: receipt | {"radiometric_metadata": case["alternate"]["metadata"]}
              for b, receipt in case["raw_native_assets"].items()}
    kernel = case["wrs"]
    red, infrared = [native.read(assets, kernel["quantization"], wavelength) for wavelength in ("B04", "B8A")]
    direct = raw + issuance.displacement_prior((0., 0.), grid, optical, camera, kernel,
                                               (red, infrared), (red, infrared))
    r, c = np.indices(grid[0])
    quadrants = 2*(r >= r.shape[0]//2) + (c >= c.shape[1]//2)
    for fold in row["overlap_folds"]:
        index = fold["quadrant"]
        quadrant = quadrants == index
        receiver = real & quadrant
        outside = real & (ndimage.distance_transform_edt(~quadrant, sampling=30) >= 600)
        donors = issuance.thin(outside, 8)
        locations = issuance.space_filling_indices(donors, 32)
        ties = tuple(axis[locations] for axis in donors)
        observed = reference[ties]
        weights = 1 / (1 + (((native_conserved[ties]-raw[ties])/[.003, .010])**2).mean(axis=1))

        def branch(source, field):
            return issuance.fit(source, field, ties, receiver, observed, weights)

        def conserved_prediction(fit):
            return estimate_ratio(fit, fit, False)[0].clip(.00005, 1.)

        shifted_support, shifted_direct, coarse_with_pan, aligned = geom[index//2]
        signed = np.asarray(directions[index//2]["measurement_shift_row_col_metres"])
        ordinary_native = conserved_prediction(branch(native_conserved, unswitched))
        direct_native = conserved_prediction(branch(direct, unswitched))
        shifted_fine = conserved_prediction(branch(shifted_support, unswitched))
        shifted_plain = conserved_prediction(branch(shifted_direct, unswitched))
        base = branch(coarse_with_pan, aligned).prediction.clip(.00005, 1.)
        zero = branch(raw, unswitched).prediction.clip(.00005, 1.)
        wrong = branch(issuance.shifted(raw, -signed, grid[1].a),
                       issuance.shifted(unswitched, -signed, grid[1].a)).prediction.clip(.00005, 1.)
        scores = {label: metrics(.5*(fine+coarse), reference[receiver])
                  for label, (fine, coarse) in {
                      trial.NO_NATIVE_PAN: (ordinary_native, base), NO_PAN: (ordinary_native, zero),
                      REVERSE_PAN: (ordinary_native, wrong), NO_DETAIL: (direct_native, base),
                      WARPED_WITH_DETAIL: (shifted_fine, base), WARPED_WITHOUT_DETAIL: (shifted_plain, base),
                  }.items()}
        previous = fold["limited_donor_scores"]["32"][trial.NO_NATIVE_PAN]
        if int(receiver.sum()) != fold["n"]:
            raise ValueError("The matched post-unblinding comparison changed the receiver pixels")
        compare_scientific_result(".json", json.dumps(previous).encode(), json.dumps(scores[trial.NO_NATIVE_PAN]).encode())
        yield {"quadrant": index, "n": fold["n"], "limited_donor_scores": {"32": scores}}


def support_interaction(records):
    """Use fixed atmospheric support to compare two same-input B8A effects."""
    scored = table(records)
    keys = ("red_mae", "nir_mae", "ndvi_mae", NIRV_STATISTIC)
    paired = {}
    for name in keys:
        effect = [(r["area"],
                   (r["scores"][WARPED_WITHOUT_DETAIL][name] - r["scores"][WARPED_WITH_DETAIL][name])
                   - (r["scores"][NO_DETAIL][name] - r["scores"][trial.NO_NATIVE_PAN][name]))
                  for r in scored]
        groups = {site: np.array([gain for region, gain in effect if site == region])
                  for site in dict(effect)}
        rng = np.random.default_rng(6413)
        draws = np.stack([x[rng.integers(0, len(x), (20_000, len(x)))].mean(axis=1)
                          for x in groups.values()], axis=1)
        weights = np.array([len(x) / len(effect) for x in groups.values()])
        geographical = rng.integers(0, len(groups), (20_000, len(groups)))
        paired[name] = {
            "gain_from_detail_in_warped_minus_unwarped_native_branch": fmean(value for _, value in effect),
            "positive_dates": sum(value > 0 for _, value in effect),
            "fixed_area_ci": np.quantile(draws @ weights, [.025, .975]).tolist(),
            "region_reweighted_ci": np.quantile(np.take_along_axis(draws, geographical, axis=1).mean(axis=1),
                                               [.025, .975]).tolist(),
            "region_mean": {site: float(x.mean()) for site, x in groups.items()},
        }
    return paired


def run():
    _, input_cases, geometry = trial.cases()
    frozen = json.loads(trial.OUT.read_bytes())
    records = []
    for period in frozen["all_frozen_dates"]:
        if not period["overlap_folds"]:
            continue
        area, date = period["area"], period["day"]
        directions = geometry["measured"][f"{area}:{date}"]
        folds = list(paired_scores(input_cases[area, date], directions, period))
        records.append({"area": area, "day": date, "overlap_folds": folds})
    paired = table(records)
    with patch.multiple(stats, CANDIDATE=trial.NO_NATIVE_PAN, METRICS=stats.METRICS+(NIRV_STATISTIC,)):
        summary = stats.robust_summary(paired)
    result = {"scope": "post-unblinding only; all matched predictions retain the same 32 donor labels and received ground support",
              "source_freeze_sha256": frozen["freeze_sha256"], "summary": summary, "rows": records,
              "b8a_support_interaction_at_fixed_atmosphere": support_interaction(records)}
    write_json(OUT, result)
    for method, effects in summary["contrasts_to_primary_method"].items():
        print(method, {metric: (round(m["gain_over_control"], 7), m["n_dates_won"], m["average_by_area"])
                       for metric, m in effects.items() if metric in ("ndvi_mae", "nir_mae", "nirv_mae")}, flush=True)


if __name__ == "__main__":
    run()

