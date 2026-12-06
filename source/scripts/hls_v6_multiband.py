"""Audit band-specific HLS residuals and physical covariates on actual paired windows."""

import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from hls_v5_bandpass import ndvi
from hls_v6_diagnosis import ROOT, RESULTS
from scientific_replay import verify_source


EQUIVALENTS = {
    "coastal": ("B01", "B01"), "blue": ("B02", "B02"), "green": ("B03", "B03"),
    "red": ("B04", "B04"), "nir": ("B8A", "B05"), "swir1": ("B11", "B06"), "swir2": ("B12", "B07"),
}
SOURCE_CONTEXT = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")


def read_native(pair):
    result, actual_grid = {}, None
    missing = []
    for item in pair["layers"]:
        key = item["side"], item["band"]
        if item["status"] != "ok":
            missing.append("/".join(key))
            continue
        path = ROOT / item["path"]
        verify_source(path, item["sha256"])
        if key in result:
            raise ValueError(f"Duplicate HLS layer {key} in {pair['day']}")
        with rasterio.open(path) as source:
            grid = source.shape, source.transform, source.crs
            if actual_grid is not None and grid != actual_grid:
                raise ValueError(f"Different HLS sampling grids on {pair['day']}")
            actual_grid = grid
            data = source.read(1)
            if key[1] != "Fmask":
                scale = .0001 if key[1].startswith("B") else .01
                data = np.where(data != source.nodata, data*scale, np.nan)
            result[key] = data
    return result, actual_grid, missing


def core_support(a):
    s_q, l_q = a["s", "Fmask"], a["l", "Fmask"]
    off = ndvi(a["s", "B04"], a["s", "B8A"])
    sa, la = s_q >> 6, l_q >> 6
    clear = ((s_q & 63) == 0) & ((l_q & 63) == 0) & (sa <= 2) & (la <= 2)
    geometry = ((a["s", "VZA"] <= 12) & (a["l", "VZA"] <= 12) &
                (np.abs(a["s", "VZA"]-a["l", "VZA"]) <= 6) & (np.abs(a["s", "SZA"]-a["l", "SZA"]) <= 6))
    bounds = np.logical_and.reduce([np.isfinite(a[k]) & (a[k] > 0) & (a[k] <= 1)
                                    for k in (("s", "B03"), ("s", "B04"), ("s", "B8A"), ("l", "B04"), ("l", "B05"))])
    return clear & geometry & bounds & (off >= .45) & (off <= .90), sa, la


def correlation(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def describer(x):
    return {"mean": float(x.mean()), "mae": float(np.mean(abs(x))), "p10": float(np.quantile(x, .1)),
            "p50": float(np.median(x)), "p90": float(np.quantile(x, .9))}


def relative_angle(a, side):
    solar, viewing = a[side, "SAA"], a[side, "VAA"]
    return abs((solar - viewing + 180) % 360 - 180)


def case(pair):
    record = {name: pair[name] for name in ("area", "day", "landsat", "sentinel", "minutes", "granule_minutes")}
    source, grid, missing = read_native(pair)
    if missing:
        return record | {"status": "missing_source", "missing": missing}, []
    use, s_a, l_a = core_support(source)
    block = ndimage.uniform_filter(use.astype(float), size=3) > .9999
    near = np.where(use, source["s", "B8A"], 0)
    span = ndimage.maximum_filter(near, size=3) - ndimage.minimum_filter(near, size=3)
    d = {band: source["s", pair[0]]-source["l", pair[1]] for band, pair in EQUIVALENTS.items()}
    ndvi_diff = ndvi(source["s", "B04"], source["s", "B8A"])-ndvi(source["l", "B04"], source["l", "B05"])
    wide = source["s", "B08"] - source["s", "B8A"]
    rededge = (source["s", "B07"] - source["s", "B05"]) / .078
    angle = relative_angle(source, "s") - relative_angle(source, "l")
    use &= np.logical_and.reduce([np.isfinite(v) for v in [*d.values(), wide, rededge, angle]])
    record["common_multiband_pixels"] = int(use.sum())
    if use.sum() < 100:
        return record | {"status": "insufficient_support"}, []
    groups = {"all": use, "both_low": use & (s_a < 2) & (l_a < 2),
              "source_medium": use & (s_a == 2) & (l_a < 2),
              "reference_medium": use & (s_a < 2) & (l_a == 2),
              "both_medium": use & (s_a == 2) & (l_a == 2),
              "smooth_source_texture": use & block & (span <= .012),
              "heterogeneous_source_texture": use & block & (span > .035)}
    results = {}
    for name, m in groups.items():
        if m.sum() < 100:
            continue
        results[name] = {
            "pixels": int(m.sum()), "ndvi_difference": describer(ndvi_diff[m]),
            "between_sensors": {term: describer(vals[m]) for term, vals in d.items()},
            "red_error_correlations": {term: correlation(vals[m], d["red"][m]) for term, vals in d.items() if term != "red"},
            "red_error_vs_msi_wide_minus_narrow": correlation(wide[m], d["red"][m]),
            "red_error_vs_msi_rededge_slope": correlation(rededge[m], d["red"][m]),
            "msi_rededge_signal": describer(rededge[m]), "msi_nir_wide_minus_narrow": describer(wide[m]),
            "s30_negative_visible_fraction": {band: float(np.mean(source["s", band][m] < 0))
                                              for band in ("B01", "B02", "B03", "B04")},
            "view_zenith_difference_deg": describer((source["s", "VZA"]-source["l", "VZA"])[m]),
            "sun_zenith_difference_deg": describer((source["s", "SZA"]-source["l", "SZA"])[m]),
            "relative_azimuth_difference_deg": describer(angle[m]),
        }
    rows = []
    for y in range(0, use.shape[0], 32):
        for x in range(0, use.shape[1], 32):
            sl = np.s_[y:y+32, x:x+32]
            m = use[sl]
            if m.sum() < 100:
                continue
            rows.append({"region": pair["area"], "date": pair["day"], "row": y, "col": x, "pixels": int(m.sum()),
                         **{f"residual_{term}": float(vals[sl][m].mean()) for term, vals in d.items()},
                         "median_source_ndvi": float(np.median(ndvi(source["s", "B04"][sl][m], source["s", "B8A"][sl][m]))),
                         "source_medium_fraction": float(np.mean(s_a[sl][m] == 2)),
                         "reference_medium_fraction": float(np.mean(l_a[sl][m] == 2)),
                         "delta_vza_deg": float(np.mean((source["s", "VZA"]-source["l", "VZA"])[sl][m])),
                         "delta_sza_deg": float(np.mean((source["s", "SZA"]-source["l", "SZA"])[sl][m]))})
    return record | {"status": "scored", "strata": results}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-expanded", action="store_true")
    phases = ("original", "expanded") if parser.parse_args().include_expanded else ("original",)
    cases, blocks, count = [], [], Counter()
    for phase in phases:
        manifest = json.loads((RESULTS / f"{phase}_native_manifest.json").read_bytes())
        expected = sum(map(len, manifest["selection"].values()))
        if expected != len(manifest["pairs"]):
            raise ValueError(f"Unfinished public inputs in {phase} ({len(manifest['pairs'])}/{expected})")
        for pair in manifest["pairs"]:
            row, local = case(pair)
            count[row["status"]] += 1
            cases.append(row)
            blocks.extend(local)
    stem = "extended" if len(phases)==2 else "original"
    report = {"phases": list(phases), "status_counts": count, "spatial_blocks": len(blocks), "cases": cases}
    target = RESULTS / f"{stem}_real_multiband_residuals.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    pd.DataFrame(blocks).to_csv(RESULTS / f"{stem}_multiband_spatial_blocks.csv", index=False, float_format="%.10g", lineterminator="\n")
    for row in cases:
        print(row["area"], row["day"], row["status"], row.get("common_multiband_pixels", 0), flush=True)


if __name__ == "__main__":
    main()
