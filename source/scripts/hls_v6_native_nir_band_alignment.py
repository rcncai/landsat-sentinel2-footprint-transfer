"""Measure a same-acquisition MSI B08-to-B8A shift on opposite native half-windows."""

from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage, optimize
from rasterio.enums import Resampling

import hls_v6_joint_sampling as sentinel
import hls_v6_landsat8_c1_prospective_trial as panel
from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = panel.inputs.BASE / "NATIVE_B08_B8A_ALIGNMENT_DIAGNOSTIC.json"
PIXEL = 10.
LIMIT = .60
FILTER_SIGMA_20M = 1.5
MIN_HALF = 2000
APPLIED = "cross_fitted_measured_alignment"
ZERO = "unmodified_native_registration"
OPPOSITE = "same_interpolation_opposite_shift"
SYMMETRIC = "same_interpolation_zero_net_shift"


def native_inputs(case):
    companion = case["alternate"]
    verify_source(ROOT / companion["metadata"], companion["xml_sha256"])
    bands = {k: v | {"radiometric_metadata": companion["metadata"]} for k, v in case["raw_native_assets"].items()}
    quantization = case["wrs"]["quantization"]
    wide, narrow = [sentinel.read(bands, quantization, k) for k in ("B08", "B8A")]
    if wide[1][2] != narrow[1][2] or (wide[1][1].a, narrow[1][1].a) != (10., 20.):
        raise ValueError("Native MSI B08 and B8A must have 10 and 20 m geometries from one datatake")
    mask_receipt = next(r for r in case["layers"] if (r["side"], r["band"]) == ("s", "Fmask"))
    verify_source(ROOT / mask_receipt["path"], mask_receipt["sha256"])
    qa, qa_grid = asset(case["layers"], "s", "Fmask")
    bits = np.nan_to_num(qa, nan=255.).astype(np.uint16)
    clear = np.isfinite(qa) & ((bits & 63) == 0) & ((bits >> 6) <= 2)
    no_cloud = remap(clear.astype(float), *qa_grid[1:], *narrow[1], Resampling.average) > .999
    valid = no_cloud & np.isfinite(narrow[0]) & (narrow[0] > .03) & (narrow[0] <= 1.)
    return wide, narrow, valid


def highpass(values, common):
    local_weight = ndimage.gaussian_filter(common.astype(float), FILTER_SIGMA_20M, mode="constant")
    local = ndimage.gaussian_filter(np.where(common, values, 0.), FILTER_SIGMA_20M, mode="constant")
    return values - np.divide(local, local_weight, out=np.full_like(values, np.nan), where=local_weight >= .985)


def read_operator(wide, narrow, valid):
    values, frame = wide
    reference, coarse = narrow
    options = {}
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            rolled = ndimage.shift(values, (y, x), order=0, mode="constant", cval=np.nan, prefilter=False)
            options[y, x] = remap(rolled, *frame[1:], *coarse, Resampling.average)
    common = valid & np.logical_and.reduce([np.isfinite(v) & (v > .03) & (v <= 1.) for v in options.values()])
    return highpass(reference, common), {name: highpass(value, common) for name, value in options.items()}, common


def interpolant(value, d):
    """Exact box-grid overlap for a subpixel translation on the original 10 m cells."""
    y, x = np.abs(d)
    sy, sx = np.where(d < 0., -1, 1)
    return ((1.-y)*(1.-x)*value[0, 0] + y*(1.-x)*value[sy, 0]
            + (1.-y)*x*value[0, sx] + y*x*value[sy, sx])


def bounded(displacement):
    return displacement * min(1., LIMIT / max(np.linalg.norm(displacement), LIMIT))


def estimate(reference, alternatives, training):
    known = reference[training].copy()
    known -= known.mean()
    typical = np.sqrt(np.dot(known, known))
    values = {key: a[training] - a[training].mean() for key, a in alternatives.items()}

    def score(d):
        comparison = interpolant(values, bounded(d))
        return -float(np.dot(known, comparison) / (typical * np.linalg.norm(comparison)))

    if typical <= 1e-6 or np.linalg.norm(values[0, 0]) <= 1e-6:
        raise ValueError("The original B08/B8A half-window has no observable structure")
    attempt = optimize.minimize(score, np.zeros(2), method="Powell", bounds=[(-LIMIT, LIMIT)] * 2,
                                options={"xtol": .0005, "ftol": 1e-9, "maxiter": 16})
    return bounded(attempt.x), -score(np.zeros(2)), -attempt.fun


def affine_evidence(reference, observed, train, held):
    tx, ty = observed[train], reference[train]
    slope, bias = np.linalg.lstsq(np.column_stack((tx, np.ones(len(tx)))), ty, rcond=None)[0]
    mae = np.mean(abs(reference[held] - (slope * observed[held] + bias)))
    return {"mae": float(mae), "correlation": float(np.corrcoef(reference[held], observed[held])[0, 1])}


def analyze(case):
    wide, narrow, valid = native_inputs(case)
    reference, variants, common = read_operator(wide, narrow, valid)
    common &= np.isfinite(reference) & np.logical_and.reduce([np.isfinite(value) for value in variants.values()])
    local = np.indices(common.shape)[0] >= common.shape[0] // 2
    evidence = []
    for half in (False, True):
        learning, evaluation = common & (local != half), common & (local == half)
        if min(learning.sum(), evaluation.sum()) < MIN_HALF:
            continue
        change, before, after = estimate(reference, variants, learning)
        measurement = interpolant(variants, change)
        wrong = interpolant(variants, -change)
        compared = {APPLIED: measurement, ZERO: variants[0, 0], OPPOSITE: wrong, SYMMETRIC: .5 * (measurement + wrong)}
        evidence.append({"half": int(half), "training_n": int(learning.sum()), "evaluation_n": int(evaluation.sum()),
                         "relative_shift_row_col_metres": (PIXEL * change).tolist(), "training_correlations": [before, after],
                         "held_out": {name: affine_evidence(reference, value, learning, evaluation) for name, value in compared.items()}})
    identity = {k: case[k] for k in ("area", "day")}
    if len(evidence) < 2:
        return identity | {"status": "not_enough_native_geometry", "halves": evidence}
    pairs = {name: {"mae": fmean(f["held_out"][name]["mae"] for f in evidence)} for name in (APPLIED, ZERO, OPPOSITE, SYMMETRIC)}
    return identity | {"status": "scored", "halves": evidence, "scores": pairs}


def run():
    cases = []
    files = {}
    for supplied, scored in ((panel.PRIOR.data.INPUTS, panel.PRIOR.OUT), (panel.inputs.INPUTS, panel.OUT)):
        captures = panel.inputs.by_date(panel.inputs.read(supplied)["dates"])
        for row in panel.inputs.read(scored)["dates"]:
            case = captures[row["area"], row["day"]]
            result = analyze(case)
            cases.append(result)
            print(result["area"], result["day"], result["status"], [v["relative_shift_row_col_metres"] for v in result["halves"]], flush=True)
        files.update({p.relative_to(ROOT).as_posix(): checksum(p) for p in (supplied, scored)})
    measured = [d for d in cases if d["status"] == "scored"]
    with patch.multiple(panel.PRIOR.scorer.paired, CANDIDATE=APPLIED, METRICS=("mae",)):
        summary = panel.PRIOR.scorer.paired.robust_summary(measured)
    write_json(OUT, {"scope": "existing opened scenes; original 20 m B8A opposite-half witness; no Landsat reflectance used in shift fitting",
                     "measured_band_pair": "Sentinel-2 B08 supplied as 10 m, B8A as 20 m",
                     "maximum_measured_norm_metres": LIMIT * PIXEL, "source_manifest_sha256": files, "dates": cases, "summary": summary})
    print(summary["n_by_area"], summary["contrasts_to_primary_method"], flush=True)


if __name__ == "__main__":
    run()
