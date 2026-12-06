"""Test area integration of narrow NIR before the Landsat grid projection."""

import argparse
import json
from unittest.mock import patch

from affine import Affine
import numpy as np
from rasterio.crs import CRS
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

import hls_v6_blend_external as trial
import hls_v6_blend_product as build
import hls_v6_joint_sampling as native
import hls_v6_paired_native_statistics as stats
from hls_v6_atmosphere import prepared_alternative, normal_factor
from hls_v6_inputs import RESULTS, write_json
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pan_sparse_transfer import SHIFTS
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table
from hls_v6_spatial_response import remap


OUT = RESULTS / "PAN_BLEND_AREA_FOOTPRINT_TEST.json"
AREA_NO_WARP = "integrated_oli_wrs_nir_footprint_without_native_warp"
AREA_MEASURED = "integrated_oli_wrs_nir_footprint_with_native_warp"
AREA_NO_DETAIL = "integrated_oli_wrs_nir_footprint_without_b8a_detail"
AREA_NO_PAN = "integrated_oli_wrs_nir_footprint_without_any_pan"
AREA_NO_NATIVE = "integrated_oli_wrs_nir_footprint_only_native_branch"
EVIDENCE = RESULTS / "PAN_BLEND_AREA_ALL_DEVELOPMENT.json"


def area_footprint(meta, grid, observation, displacement):
    values, transform, crs = observation
    dy, dx = displacement
    moved = transform * Affine.translation(dx/transform.a, dy/abs(transform.e))
    shape, affine, srid = grid
    landsat_crs = CRS.from_epsg(meta["native_wrs_epsg"])
    landsat_transform = Affine(*meta["native_wrs_transform"][:6])
    x0, y0, x1, y1 = transform_bounds(srid, landsat_crs, *array_bounds(*shape, affine))
    window = from_bounds(x0-120, y0-120, x1+120, y1+120, transform=landsat_transform)
    left, top = int(np.floor(window.col_off)), int(np.floor(window.row_off))
    raw_shape = (int(np.ceil(window.row_off+window.height))-top,
                 int(np.ceil(window.col_off+window.width))-left)
    raw_transform = landsat_transform * Affine.translation(left, top)
    integrated = remap(values, moved, crs, raw_shape, raw_transform, landsat_crs, Resampling.average)
    return remap(integrated, raw_transform, landsat_crs, *grid, Resampling.cubic)


def replace_nir(product, band):
    return np.stack((product[..., 0], band), axis=-1)


def prepare_transfer(case, directions):
    raw, actual, grid, zero, eligible, real, geometry = build.prepare(case, directions)
    optical, _, alt, _, _, _, platform = prepared_alternative(case["alternate"], case)
    alt0 = np.stack([alt[name] for name in native.PRIMARY], axis=-1) - raw
    meta = case["wrs"]
    sources = {name: r | {"radiometric_metadata": case["alternate"]["metadata"]}
               for name, r in case["raw_native_assets"].items()}
    (coarse, coarse_grid), (wide, wide_grid) = [native.read(sources, meta["quantization"], k) for k in ("B8A", "B08")]
    fine, _ = native.conserved_sharpen(wide, wide_grid, coarse, coarse_grid)
    unaltered = remap(coarse, coarse_grid[1], coarse_grid[2], *grid, Resampling.average)
    factor = SHIFTS[platform][1][0] * normal_factor(optical, "B8A")

    def response(observation, d):
        return raw[..., 1] + factor * (area_footprint(meta, grid, observation, d) - unaltered)

    fine_source = fine, *wide_grid[1:]
    coarse_source = coarse, *coarse_grid[1:]
    native_zero = replace_nir(zero, response(fine_source, (0., 0.)))
    direct_zero = replace_nir(zero, response(coarse_source, (0., 0.)))
    alternative_geometries = []
    for shape, d in zip(geometry, directions, strict=True):
        old_conserved, old_direct, _, _ = shape
        shift = d["measurement_shift_row_col_metres"]
        alternative_geometries.append((replace_nir(old_conserved, response(fine_source, shift)),
                                       replace_nir(old_direct, response(coarse_source, shift))))
    return raw, actual, grid, zero, eligible, real, geometry, alt0, native_zero, direct_zero, alternative_geometries


def compare(case, row, directions):
    raw, actual, grid, zero, _, real, geometry, alt0, native_zero, direct_zero, alternative_geometries = prepare_transfer(case, directions)
    rr, cc = np.indices(grid[0])
    quadrant = 2*(rr >= grid[0][0]//2)+(cc >= grid[0][1]//2)
    for block in row["overlap_folds"]:
        q = block["quadrant"]
        local = quadrant == q
        receiver = real & local
        outside = real & (ndimage.distance_transform_edt(~local, sampling=30)>=600)
        eligible = build.thin(outside, 8)
        select = build.space_filling_indices(eligible, 32)
        indices = tuple(axis[select] for axis in eligible)
        labels = actual[indices]
        weights = 1/(1+(((zero[indices]-raw[indices])/[.003,.010])**2).mean(axis=1))
        _, _, warped, atm = geometry[q//2]

        def fit(fields, d):
            return build.fit(fields, d, indices, receiver, labels, weights)

        spatial, direct = alternative_geometries[q//2]
        joined = fit(warped, atm)
        no_shift = fit(native_zero, alt0)
        spectral_native = estimate_ratio(no_shift, no_shift, False)[0].clip(.00005, 1.)
        standalone = fit(direct_zero, alt0)
        no_detail = estimate_ratio(standalone, standalone, False)[0].clip(.00005, 1.)
        aligned_coarse = joined.prediction.clip(.00005, 1.)
        unshifted_coarse = fit(raw, alt0).prediction.clip(.00005, 1.)
        predictions = {AREA_MEASURED: build.predict(fit(direct, atm), fit(spatial, atm), joined),
                       AREA_NO_WARP: .5*(spectral_native+aligned_coarse),
                       AREA_NO_DETAIL: .5*(no_detail+aligned_coarse),
                       AREA_NO_PAN: .5*(spectral_native+unshifted_coarse),
                       AREA_NO_NATIVE: spectral_native}

        if int(receiver.sum()) != block["n"]:
            raise ValueError("The physical footprint must preserve the reference pixels")
        old = block["limited_donor_scores"]["32"]
        candidate = {key: metrics(val, actual[receiver]) for key, val in predictions.items()}
        if not all(np.isfinite(tuple(r.values())).all() for r in candidate.values()):
            raise ValueError("The new transfer must score on the same eligible pixels")
        scores = {key: old[key] for key in (trial.NO_NATIVE_PAN, trial.CANDIDATE)} | candidate
        yield {"quadrant": q, "n": int(receiver.sum()), "limited_donor_scores": {"32": scores}}


def evaluate(catalogue, alignments, rows):
    for archived in rows:
        if not archived["overlap_folds"]:
            continue
        key = archived["site"], archived["day"]
        tests = list(compare(catalogue[key], archived, alignments[":".join(key)]))
        yield {"area": archived["area"], "site": key[0], "day": key[1], "overlap_folds": tests}


def paired(rows):
    dates = table(rows)
    outcome = {}
    for kind in (AREA_NO_WARP, AREA_MEASURED, AREA_NO_DETAIL):
        with patch.multiple(stats, CANDIDATE=kind, METRICS=stats.METRICS+(NIRV_STATISTIC,)):
            outcome[kind] = stats.robust_summary(dates)
    return outcome


def history():
    import hls_v6_band_anchor_development as anchor
    from hls_v6_support_blend_ablation import OUT as DEVELOPMENT
    groups = {
        "pareto_v61": (anchor.trial.HLS, anchor.trial.ALIGNMENT),
        "earlier_pan": (anchor.earlier.HLS_INPUTS, anchor.earlier.OBSERVATIONS),
        "direct_pan": (anchor.direct_trial.HLS, anchor.direct_trial.ALIGNMENT),
    }
    known = json.loads(DEVELOPMENT.read_bytes())["rows"]
    output = []
    for label, (manifest, aligned) in groups.items():
        inputs, geometry = json.loads(manifest.read_bytes()), json.loads(aligned.read_bytes())
        cases = {(r["area"], r["day"]): r for r in inputs["dates"]}
        if any((r["site"], r["day"]) not in cases for r in known if r["prior_study"]==label):
            cases = {(r.get("area", r.get("site")), r["day"]): r for r in inputs["dates"]}
        captures = list(evaluate(cases, geometry["diagnostics"], [r for r in known if r["prior_study"]==label]))
        output.extend(captures)
        print("reopened", label, len(captures), flush=True)
    return output


def run(use_history):
    _, catalogue, geometry = trial.cases()
    old = json.loads(trial.OUT.read_bytes())
    latest = list(evaluate(catalogue, geometry["measured"], old["all_frozen_dates"]))
    latest_result = {"scope": "post-unblinding intervention limited to area averaging for the WRS narrow-NIR response",
                     "freeze_of_reused_data": old["freeze_sha256"], "outcomes": paired(latest), "rows": latest}
    write_json(OUT, latest_result)
    frames = {"iowa_and_lublin_reopened": latest}
    if use_history:
        frames["six_prior_regions_reopened"] = history()
        frames["all_open"] = latest+frames["six_prior_regions_reopened"]
        outputs = {key: paired(rows) for key, rows in frames.items()}
        write_json(EVIDENCE, {"scope": "development on opened scenes only", "paired": outputs, "rows": frames})
    for sample, rows in frames.items():
        score = paired(rows)[AREA_NO_WARP]["contrasts_to_primary_method"]
        for name in (trial.NO_NATIVE_PAN, AREA_NO_DETAIL, AREA_NO_PAN):
            print(sample, name, {m: (s["gain_over_control"], s["n_dates_won"], s["average_by_area"])
                                 for m, s in score[name].items() if m in ("ndvi_mae", "nir_mae", NIRV_STATISTIC)}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--history", action="store_true")
    run(cli.parse_args().history)


