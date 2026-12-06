"""Test whether failed NIR consistency follows actual cirrus or shadow evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import rasterio
from scipy import ndimage, stats

from hls_v5_bandpass import ndvi
from hls_v5_products import crop, credentials
from hls_v6_atmosphere import prepared_alternative
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_transfer_external import RECEIPT, locked
from scientific_replay import verify_source


RAW = R6/"within_scene_toc_cloud_context"
LAYERS = (("l", "B09", .0001), ("l", "B10", .01), ("s", "B09", .0001), ("s", "B10", .0001))
ACQUISITIONS = RESULTS/"actual_within_scene_cloud_inputs.json"
OUT = RESULTS/"actual_within_scene_cloud_diagnostic.json"


def collect():
    document = locked(check_catalogues=True)
    items = {x["id"]: x for name in document["source_metadata_sha256"]
             for x in json.loads((ROOT/name).read_bytes())["records"]}
    records = [r for r in json.loads(RECEIPT.read_bytes())["dates"] if r["status"] == "ok"]
    token = credentials([(r["day"], r["nominated_gap_minutes"], items[r["landsat"]], items[r["sentinel"]]) for r in records])
    RAW.mkdir(exist_ok=True)

    def receive(r):
        name = {"l": r["landsat"], "s": r["sentinel"]}
        arrays = [crop(r["area"], r["day"], s, b, items[name[s]], token, destination=RAW,
                       center=document["centers"][r["area"]], path_root=ROOT) for s, b, _ in LAYERS]
        return {"area": r["area"], "day": r["day"], "layers": arrays}

    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(receive, records))
    write_json(ACQUISITIONS, {"dates": rows, "sources": ["https://hls.gsfc.nasa.gov/spectral-bands/",
                                                       "https://hls.gsfc.nasa.gov/products-description/l30/"]})
    print("Additional observed bands", sum(a["status"] == "ok" for p in rows for a in p["layers"]), flush=True)


def describe(v):
    return np.quantile(v, [.10, .50, .90]).tolist() if len(v) else None


def correlation(x, y):
    return float(stats.spearmanr(x, y).statistic) if len(x) > 20 and np.ptp(x) > 0 and np.ptp(y) > 0 else None


def source_layers(row, receipt):
    arrays = {}
    a = next(s for s in receipt["layers"] if s["side"] == "l" and s["band"] == "B04")
    with rasterio.open(ROOT/a["path"]) as r:
        shape, transform, crs = r.shape, r.transform, r.crs
    layer_scale = {(s, b): scale for s, b, scale in LAYERS}
    for k in row["layers"]:
        if k["status"] != "ok":
            continue
        p = ROOT/k["path"]
        verify_source(p, k["sha256"])
        key = k["side"], k["band"]
        with rasterio.open(p) as r:
            if r.shape != shape or not r.transform.almost_equals(transform, precision=1e-7):
                raise ValueError("Thin-cloud bands do not use the matched reflectance crop")
            if r.crs != crs and not same_projected_mapping(r.crs.to_wkt(), crs.to_wkt()):
                raise ValueError("Thin-cloud bands do not use an equivalent UTM projection")
            dn = r.read(1)
            arrays[key] = np.where(dn != r.nodata, dn*layer_scale[key], np.nan)
    return arrays


def case(row, receipt):
    a, _, _, common, _, _, _ = prepared_alternative(receipt["alternate"], receipt)
    measurements = source_layers(row, receipt)
    s30, l30 = (a["s", "B04"], a["s", "B8A"]), (a["l", "B04"], a["l", "B05"])
    target = {"nir": l30[1] - s30[1], "red": l30[0] - s30[0], "green": a["l", "B03"] - a["s", "B03"],
              "blue": a["l", "B02"] - a["s", "B02"], "swir1": a["l", "B06"] - a["s", "B11"],
              "swir2": a["l", "B07"] - a["s", "B12"], "ndvi": ndvi(*l30) - ndvi(*s30)}
    source = {f"{s}_{b}": m for (s, b), m in measurements.items()}
    if ("l", "B09") in measurements and ("s", "B10") in measurements:
        source["l_minus_s_cirrus"] = measurements["l", "B09"] - measurements["s", "B10"]
    for side in "ls":
        cloudy = ((a[side, "Fmask"] & 10) != 0) & (a[side, "Fmask"] != 255)
        if cloudy.any():
            source[f"{side}_distance_to_flagged_cloud_shadow"] = ndimage.distance_transform_edt(~cloudy, sampling=30)
    by_feature = {}
    for name, values in source.items():
        valid = common & np.isfinite(values)
        val, r = values[valid], target["nir"][valid]
        if len(val) < 100:
            continue
        lo, hi = np.quantile(val, [.25, .75])
        by_feature[name] = {"quantiles": describe(val), "n": int(len(val)),
                            "nir_spearman": correlation(val, r),
                            "nir_at_low_and_high_feature_quartiles": [describe(r[val <= lo]), describe(r[val >= hi])]}
    cohort = {channel: describe(z[common & np.isfinite(z)]) for channel, z in target.items()}
    return {"area": row["area"], "day": row["day"], "n_common_pixels": int(common.sum()),
            "l30_minus_s30_p10_median_p90": cohort, "associations": by_feature}


def score():
    acquired = json.loads(ACQUISITIONS.read_bytes())["dates"]
    receipts = {(x["area"], x["day"]): x for x in json.loads(RECEIPT.read_bytes())["dates"] if x["status"] == "ok"}
    cases = [case(a, receipts[a["area"], a["day"]]) for a in acquired]
    write_json(OUT, {"scope": "post-score development attribution; frozen transfer outcomes are unchanged", "dates": cases})
    for c in cases:
        if c["area"] == "dookie" and c["day"] in {"2025-05-11", "2025-07-30"}:
            print(c["day"], c["n_common_pixels"], c["l30_minus_s30_p10_median_p90"], flush=True)
            for key, r in c["associations"].items():
                print(key, r["quantiles"], r["nir_spearman"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "score"))
    {"collect": collect, "score": score}[parser.parse_args().phase]()
