"""Reproduce two-band product diagnostics on the frozen German HLS support."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from hls_v5_bandpass import ndvi, responses
from hls_v5_observable_test import closest_published
from hls_v5_products import GREEN_SHIFT, SHIFTS, SATELLITES, product_arrays, red_projection


ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "results/hls_bandpass_v5"
RESULTS = ROOT / "results/hls_v6"
PROTO = RESULTS / "DIAGNOSTIC_PROTOCOL.md"


def average_absolute(values):
    return float(np.mean(np.abs(values)))


def prepare(pair, training, instrument):
    a, grid = product_arrays(pair)
    g, s_r, s_n = (a["s", code] for code in ("B03", "B04", "B8A"))
    l_r, l_n = (a["l", code] for code in ("B04", "B05"))
    s_q, l_q = a["s", "Fmask"], a["l", "Fmask"]
    aq_s, aq_l = s_q >> 6, l_q >> 6
    diff_v = np.abs(a["s", "VZA"]-a["l", "VZA"])
    diff_s = np.abs(a["s", "SZA"]-a["l", "SZA"])
    qa = ((s_q & 63) == 0) & ((l_q & 63) == 0) & (aq_s <= 2) & (aq_l <= 2)
    finite = np.logical_and.reduce([np.isfinite(v) & (v > 0) & (v <= 1) for v in (g, s_r, s_n, l_r, l_n)])
    usable = qa & finite
    original = ndvi(s_r, s_n)
    keep = usable & (a["s", "VZA"] <= 12) & (a["l", "VZA"] <= 12) & (diff_v <= 6) & (diff_s <= 6)
    keep &= (original >= .45) & (original <= .90)
    reference = ndvi(l_r, l_n)
    r_only = ndvi(l_r, s_n)
    n_only = ndvi(s_r, l_n)
    red_part = ((original-r_only) + (n_only-reference))/2
    nir_part = ((original-n_only) + (r_only-reference))/2
    np.testing.assert_allclose((red_part+nir_part)[keep], (original-reference)[keep], atol=1e-14, rtol=0)

    sensor = SATELLITES[pair["sentinel_platform"]]
    (r_a, r_b), (n_a, n_b) = SHIFTS[sensor]
    g_a, g_b = GREEN_SHIFT[sensor]
    raw_r, raw_n, raw_g = (s_r-r_b)/r_a, (s_n-n_b)/n_a, (g-g_b)/g_a
    weights = red_projection(sensor, instrument)
    r_projection = weights[0]*raw_g + weights[1]*raw_r
    data = pd.DataFrame({"msi_red": raw_r[keep], "msi_nir": raw_n[keep], "hls_nir": s_n[keep],
                         "msi_ndvi": ndvi(raw_r[keep], raw_n[keep])})
    both, published_red, _, _ = closest_published(training[training.sensor.eq(sensor)], data)
    paper_full = np.full(keep.shape, np.nan)
    paper_red = np.full(keep.shape, np.nan)
    paper_full[keep], paper_red[keep] = both, published_red
    cloud = ((s_q | l_q) & 0b1110) != 0
    distance = ndimage.distance_transform_edt(~cloud) if cloud.any() else np.full(cloud.shape, np.inf)
    safe_local = ndimage.binary_erosion(usable, structure=np.ones((3, 3)))
    values = np.where(usable, s_n, 0)
    local_range = ndimage.maximum_filter(values, size=3) - ndimage.minimum_filter(values, size=3)
    scalars = {"reference": reference, "hls": original, "reference_red_only": r_only,
               "reference_nir_only": n_only, "both_reference": reference,
               "published_red_only": paper_red, "published_full": paper_full, "v5_green_red": ndvi(r_projection, s_n)}
    return {
        "keep": keep, "local_valid": safe_local, "qa_valid": usable, "qa_s": aq_s, "qa_l": aq_l,
        "scene_grid": grid, "diff_zenith": diff_v, "diff_solar": diff_s, "distance": distance, "local_range": local_range,
        "s_red": s_r, "l_red": l_r, "s_nir": s_n, "l_nir": l_n, "estimated_red": r_projection,
        "red_part": red_part, "nir_part": nir_part, "indices": scalars,
    }


def scores(c, keep):
    target = c["indices"]["reference"]
    r = (c["s_red"]-c["l_red"])[keep]
    n = (c["s_nir"]-c["l_nir"])[keep]
    shape_change = (c["estimated_red"]-c["s_red"])[keep]
    cr, cn = c["red_part"][keep], c["nir_part"][keep]
    return {
        "n": int(keep.sum()), "native_red_mae": average_absolute(r), "native_nir_mae": average_absolute(n),
        "native_red_bias": float(r.mean()), "native_nir_bias": float(n.mean()),
        "green_red_change_mae": average_absolute(shape_change),
        "green_red_change_same_sign_as_needed": float(np.mean(shape_change*(-r) > 0)),
        "green_red_change_to_required_correlation": float(np.corrcoef(shape_change, -r)[0, 1]),
        "ndvi_mae": {key: average_absolute((v-target)[keep]) for key, v in c["indices"].items() if key != "reference"},
        "component_red_abs": average_absolute(cr), "component_nir_abs": average_absolute(cn),
        "component_red_rms": float(np.sqrt(np.mean(cr**2))), "component_nir_rms": float(np.sqrt(np.mean(cn**2))),
        "component_signed_covariance": float(np.mean((cr-cr.mean())*(cn-cn.mean()))),
    }


def strata(c):
    keep = c["keep"]
    local = c["local_valid"]
    span = c["local_range"]
    groups = {
        "texture_0_012": local & (span <= .012), "texture_012_035": local & (span > .012) & (span <= .035),
        "texture_gt_035": local & (span > .035), "aerosol_0_or_1_both": np.maximum(c["qa_s"], c["qa_l"]) < 2,
        "aerosol_2_either": np.maximum(c["qa_s"], c["qa_l"]) == 2,
        "vza_diff_0_3": c["diff_zenith"] <= 3, "vza_diff_3_6": c["diff_zenith"] > 3,
        "sza_diff_0_3": c["diff_solar"] <= 3, "sza_diff_3_6": c["diff_solar"] > 3,
        "cloud_within_300m": c["distance"] <= 10, "cloud_beyond_300m": c["distance"] > 10,
    }
    groups.update({f"s30_aerosol_{s}_l30_aerosol_{l}": (c["qa_s"] == s) & (c["qa_l"] == l)
                   for s in range(3) for l in range(3)})
    return {key: scores(c, keep & mask) for key, mask in groups.items() if (keep & mask).sum() >= 100}


def spatial_blocks(c, date):
    frame = []
    ny, nx = c["keep"].shape
    for y in range(0, ny, 32):
        for x in range(0, nx, 32):
            block = np.zeros((ny, nx), dtype=bool)
            block[y:y+32, x:x+32] = True
            inside = c["keep"] & block
            if inside.sum() >= 100:
                item = scores(c, inside)
                vi = item.pop("ndvi_mae")
                frame.append({"date": date, "row": y, "column": x, **item, **vi})
    return frame


def condition_scene(c):
    """Estimate a residual shift in NIR training blocks and apply it to held-out blocks."""
    stable = ndimage.binary_erosion(c["qa_valid"], structure=np.ones((7, 7)))
    keep = c["keep"] & stable
    field = c["qa_valid"].astype(float)
    counts = ndimage.gaussian_filter(field, 2, mode="nearest")
    def high_pass(arr):
        filled = np.where(c["qa_valid"], arr, 0)
        smooth = ndimage.gaussian_filter(filled, 2, mode="nearest")
        return filled - np.divide(smooth, counts, out=np.zeros_like(smooth), where=counts > 0)
    source = high_pass(c["s_nir"])
    reference = high_pass(c["l_nir"])
    yy, xx = np.indices(keep.shape)
    folds = ((yy//32 + xx//32) % 2).astype(bool)
    def shifted(a, dy, dx):
        return ndimage.map_coordinates(a, [yy+dy, xx+dx], order=1, mode="nearest")
    output = []
    for training in (True, False):
        fit = keep & (folds == training)
        test = keep & (folds != training)
        if min(fit.sum(), test.sum()) < 100:
            continue
        tests = [(dy, dx) for dy in np.arange(-1.25, 1.26, .25) for dx in np.arange(-1.25, 1.26, .25)]
        merit = {combo: float(np.corrcoef(shifted(source, *combo)[fit], reference[fit])[0, 1]) for combo in tests}
        dy, dx = max(merit, key=merit.get)
        adjusted_r = shifted(c["s_red"], dy, dx)
        adjusted_n = shifted(c["s_nir"], dy, dx)
        output.append({
            "training_parity": int(training), "training_n": int(fit.sum()), "test_n": int(test.sum()),
            "source_pull_offset_rc_pixels": [float(dy), float(dx)],
            "phy_test_nir_highpass_corr_official": float(np.corrcoef(source[test], reference[test])[0, 1]),
            "phy_test_nir_highpass_corr_shifted": float(np.corrcoef(shifted(source, dy, dx)[test], reference[test])[0, 1]),
            "test_red_mae_official": average_absolute((c["s_red"]-c["l_red"])[test]),
            "test_red_mae_shifted": average_absolute((adjusted_r-c["l_red"])[test]),
            "test_ndvi_mae_official": average_absolute((c["indices"]["hls"]-c["indices"]["reference"])[test]),
            "test_ndvi_mae_shifted": average_absolute((ndvi(adjusted_r, adjusted_n)-c["indices"]["reference"])[test]),
        })
    return output


def common_coarse_scale(c):
    native_errors, means = [], []
    keep = c["keep"]
    for y in range(0, keep.shape[0]-2, 3):
        for x in range(0, keep.shape[1]-2, 3):
            sl = np.s_[y:y+3, x:x+3]
            if not keep[sl].all():
                continue
            values = {name: c[name][sl] for name in ("s_red", "s_nir", "l_red", "l_nir")}
            sr, sn, lr, ln = (values[key] for key in ("s_red", "s_nir", "l_red", "l_nir"))
            native_errors.append((average_absolute(sr-lr), average_absolute(ndvi(sr, sn)-ndvi(lr, ln))))
            means.append((abs(float(sr.mean()-lr.mean())),
                          abs(float(ndvi(sr.mean(), sn.mean()) - ndvi(lr.mean(), ln.mean())))))
    return {"full_90m_cells": len(means), "native_30m_mae_red_ndvi": np.mean(native_errors, axis=0).tolist(),
            "common_90m_mae_red_ndvi": np.mean(means, axis=0).tolist()}


def main():
    pair_source = PRIOR / "development_native_product_manifest.json"
    original_scores = json.loads((PRIOR / "development_native_product_results.json").read_bytes())["pairs"]
    training = pd.read_csv(PRIOR / "grassland_paired_spectra.csv")
    manifest = json.loads(pair_source.read_bytes())
    instrument = responses()
    scenes, blocks = [], []
    for pair, reference in zip(manifest["pairs"], original_scores, strict=True):
        assert pair["day"] == reference["day"]
        values = prepare(pair, training, instrument)
        current = scores(values, values["keep"])
        assert current["n"] == reference["common_pixels"]
        np.testing.assert_allclose(current["ndvi_mae"]["hls"], reference["ndvi_mae"]["hls"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(current["ndvi_mae"]["published_full"], reference["ndvi_mae"]["published_form"], rtol=0, atol=1e-12)
        scenes.append({"date": pair["day"], "metadata_minutes": pair["minutes"], "matched": current, "strata": strata(values),
                       "cross_block_shift": condition_scene(values), "cross_resolution": common_coarse_scale(values)})
        blocks.extend(spatial_blocks(values, pair["day"]))
    output = {
        "scope": "V5 independently reproduced plus V6 two-component and spatial diagnostic; all development",
        "independent_development_dates": len(scenes),
        "equal_date_ndvi_mae": {key: float(np.mean([row["matched"]["ndvi_mae"][key] for row in scenes]))
                                for key in scenes[0]["matched"]["ndvi_mae"]},
        "scenes": scenes,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "paired_error_decomposition.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    pd.DataFrame(blocks).to_csv(RESULTS / "decomposition_spatial_blocks.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(json.dumps({"ndvi": output["equal_date_ndvi_mae"], "shifts": [v["cross_block_shift"] for v in scenes],
                      "scale": [v["cross_resolution"] for v in scenes]}, indent=2))


if __name__ == "__main__":
    main()
