"""Test measured panchromatic displacement against actual HLS 30 m reflectance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json

from affine import Affine
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage

from hls_v5_bandpass import ndvi
from hls_v5_products import LAYERS, checksum, credentials, crop
from hls_v6_inputs import R6, RESULTS, ROOT, timestamp_id, write_json
from hls_v6_multiband import core_support, read_native
from hls_v6_pan_registration_probe import OUT as PAN_RESULTS, RECEIPTS as PAN_RECEIPTS, open_raster
from hls_v6_spatial_response import remap


RAW = R6 / "pan_hls_transfer_31tcj12"
CATALOG = R6 / "stac_pan_probe_ls2s2_31tcj12.json"
IN = RESULTS / "PAN_HLS_REAL_INPUTS.json"
OUT = RESULTS / "PAN_HLS_REAL_TRANSFER_PROBE.json"
AREA = "pan31tcj12"


def collect():
    RAW.mkdir(exist_ok=True)
    pan = json.loads(PAN_RECEIPTS.read_bytes())
    cat = {x["id"]: x for x in json.loads(CATALOG.read_bytes())["records"]}
    pair = []
    for day, row in pan["paired_hls"].items():
        l, s = cat[row["l"]], cat[row["s"]]
        pair.append((day, row["reported_catalogue_gap_minutes"], l, s))
    auth = credentials(pair)
    scenes = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for day, gap, l, s in pair:
            jobs = [pool.submit(crop, AREA, day, side, band, image, auth, destination=RAW,
                                center=pan["catalog_point"], path_root=ROOT)
                    for side, image in (("l", l), ("s", s)) for band in LAYERS[side]]
            scenes.append({"area": AREA, "day": day, "catalogue_gap_minutes": gap,
                           "granule_time_gap_minutes": abs((timestamp_id(l) - timestamp_id(s)).total_seconds())/60,
                           "landsat": l["id"], "sentinel": s["id"], "layers": [j.result() for j in jobs]})
    write_json(IN, {"published_source_record_sha256": checksum(PAN_RECEIPTS), "dates": scenes})
    print([(r["day"], sum(b["status"] == "ok" for b in r["layers"])) for r in scenes], flush=True)


def analysis(scene, subwindows, method):
    actual, grid, missing = read_native(scene)
    if missing:
        return {"area": scene["area"], "day": scene["day"], "unavailable": missing}
    clear, _, _ = core_support(actual)
    source_hls = np.stack((actual["s", "B04"], actual["s", "B8A"]))
    target_hls = np.stack((actual["l", "B04"], actual["l", "B05"]))
    s, sg = open_raster(subwindows, "s_bands", [3, 8])
    sm, _ = open_raster(subwindows, "s_mask", 1)
    l, lg = open_raster(subwindows, "l_bands", [4, 5])
    lm, _ = open_raster(subwindows, "l_mask", 1)
    s, l = np.where((s > -10000) & (sm == 0), s*.0001, np.nan), np.where((l > -10000) & (lm == 0), l*.0001, np.nan)
    if sg[2] != grid[2] or lg[2] != grid[2]:
        raise ValueError("The same-date provider samples and HLS do not share the documented UTM system")
    initial = np.array([remap(z, sg[1], sg[2], *grid, Resampling.average) for z in s])
    received = np.array([remap(z, lg[1], lg[2], *grid, Resampling.average) for z in l])
    quality = clear & np.isfinite(initial).all(axis=0) & np.isfinite(received).all(axis=0)
    agreement = {"LS2S2_L2_to_same_day_HLS_cross_pixel_correlation": [float(np.corrcoef(r[quality], h[quality])[0,1])
                                                                         for r, h in zip(received,target_hls,strict=True)],
                 "LS2S2_S2_to_same_day_HLS_cross_pixel_correlation": [float(np.corrcoef(r[quality], h[quality])[0,1])
                                                                         for r, h in zip(initial,source_hls,strict=True)]} if quality.any() else {}
    rr, cc = np.indices(grid[0])
    world_y = grid[1].f + grid[1].e*(rr+.5)
    native_split = sg[1].f + sg[1].e*sg[0][0]/2
    report = []
    for i, candidate in enumerate(method):
        receiver = quality & ((world_y > native_split) == (i==0))
        trial = {"official": source_hls}
        movement = np.array(candidate["measurement_shift_row_col_metres"])
        for sign, subset in product((1, -1), ("red_only", "both")):
            offset = sg[1] * Affine.translation(sign*movement[1]/sg[1].a, sign*movement[0]/sg[1].a)
            transformed = np.array([remap(z, offset, sg[2], *grid, Resampling.average) for z in s])
            update = transformed-initial
            if subset == "red_only":
                update[1] = 0
            trial[f"pan_{'observed' if sign==1 else 'opposite'}_{subset}"] = source_hls+update
        trial["ordinary_pan_shift"] = np.array([ndimage.shift(z, movement/grid[1].a, order=1,
                                                              prefilter=False, mode="constant", cval=np.nan) for z in source_hls])
        receiver &= np.logical_and.reduce([np.isfinite(z).all(axis=0) for z in trial.values()])
        if receiver.sum() < 100:
            continue
        truth = ndvi(*target_hls)[receiver]
        comparison = {name: {"ndvi_mae": float(np.mean(abs(ndvi(*z)[receiver]-truth))),
                             "red_mae": float(np.mean(abs(z[0,receiver]-target_hls[0,receiver]))),
                             "nir_mae": float(np.mean(abs(z[1,receiver]-target_hls[1,receiver])))}
                      for name,z in trial.items()}
        report.append({"hemisphere_of_local_window": "north" if i == 0 else "south", "n": int(receiver.sum()),
                       "field_measured_pan_receiver_independent_row_col_metres": movement.tolist(), "scores": comparison})
    return {"area": scene["area"], "day": scene["day"], "common_scope": int(quality.sum()),
            "sustained_matching_scene_evidence": agreement, "checks": report}


def score():
    scenes = json.loads(IN.read_bytes())
    if checksum(PAN_RECEIPTS) != scenes["published_source_record_sha256"]:
        raise ValueError("Original PAN input provenance changed")
    pan = json.loads(PAN_RECEIPTS.read_bytes())["sources"]
    prior = json.loads(PAN_RESULTS.read_bytes())["folds"]
    rows = [analysis(r, pan[r["day"]], prior[r["day"]]) for r in scenes["dates"]]
    write_json(OUT, {"cases": rows, "scope": "actual HLS L30 and S30 plus independent archived PAN displacement",
                     "publication_source": "https://doi.org/10.5281/zenodo.15471890",
                     "same_day_timestamp_limit": "HLS pair times verified; LS2S2 publishes acquisition dates only"})
    for r in rows:
        print(r, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("collect", "score"))
    {"collect": collect, "score": score}[p.parse_args().phase]()
