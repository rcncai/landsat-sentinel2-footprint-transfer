"""Measure subpixel displacement using true native MSI green/red and Landsat PAN."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage

import hls_v6_joint_sampling as joint
from hls_v6_atmosphere import path_for, tokens
from hls_v6_inputs import ROOT, RESULTS, write_json
from hls_v6_pan_native_development import NATIVE, RECEIPT, RECEIPT_FULL
from hls_v6_pan_registration_probe import EXPANDED_RECEIPTS, RECEIPTS as SAMPLE, fit_shift, hp, open_raster
from hls_v6_spatial_response import cut_sentinel, remap
from scientific_replay import verify_source


OUT = RESULTS/"PAN_DIRECT_ORIGINAL_MSI_ALIGNMENT.json"
FULL_OUT = RESULTS/"PAN_DIRECT_ORIGINAL_MSI_FULL_ALIGNMENT.json"


def acquire_green(receipts, root):
    rows = [r for r in receipts if r["status"] == "ok"]
    catalogue = {(r["area"],r["day"]): json.loads(path_for(r,"stac.json",root/"sen2cor").read_bytes()) for r in rows}
    authorization = tokens(catalogue.values())

    def capture(row):
        source = catalogue[row["area"],row["day"]]
        if source["id"] != row["alternate"]["alt_sentinel"]:
            raise ValueError("Original green requires the same Sentinel acquisition and processing release")
        ref = next(x for x in row["layers"] if x["side"] == "s" and x["band"] == "B04")
        verify_source(ROOT/ref["path"],ref["sha256"])
        with rasterio.open(ROOT/ref["path"]) as image:
            grid = image.shape, image.transform, image.crs
        return ":".join((row["area"],row["day"])),cut_sentinel(row, source, authorization, grid, "B03",directory=root/"spatial")

    with ThreadPoolExecutor(max_workers=7) as pool:
        return dict(pool.map(capture, rows))


def original_displacement(row, companion, pan_record):
    alt = row["alternate"]
    verify_source(ROOT/alt["metadata"],alt["xml_sha256"])
    bands = {"B03": companion, "B04": row["raw_native_assets"]["B04"]}
    g, r = (joint.read(bands,row["wrs"]["quantization"],b) for b in ("B03", "B04"))
    if g[1] != r[1]:
        raise ValueError("Native Sentinel visible bands must use the exact same 10 m grid")
    rgrid = r[1]
    if rgrid[1].a != 10 or rgrid[1].e != -10:
        raise ValueError("Unexpected Sentinel visible resolution")
    pan, pgrid = open_raster(pan_record,"p_bands",1)
    mask, mask_grid = open_raster(pan_record,"p_mask",1)
    if pgrid != mask_grid or pgrid[1].a != 15 or pgrid[1].e != -15 or rgrid[2] != pgrid[2]:
        raise ValueError("The paired 15 m Landsat context and native MSI do not share the registered coordinate system")
    source_reflectance = .48*g[0]+.52*r[0]
    p = hp(np.where((mask==0) & (pan>-10000),pan*.0001,np.nan))
    q = hp(remap(source_reflectance,rgrid[1],rgrid[2],*pgrid,Resampling.average))
    l, _ = np.indices(pgrid[0])
    y = pgrid[1].f + pgrid[1].e*(l+.5)
    item = next(x for x in row["layers"] if x["side"] == "s" and x["band"] == "B04")
    with rasterio.open(ROOT/item["path"]) as data:
        split = data.transform.f + data.transform.e*data.height*.5
    fitted = []
    for target_north in (True,False):
        receiver = (y>split)==target_north
        movement, baseline, camera = fit_shift(p,q,~receiver)
        offset_q = ndimage.shift(q,movement,order=1,mode="constant",cval=np.nan,prefilter=False)
        good = receiver & np.isfinite(p) & np.isfinite(q) & np.isfinite(offset_q)
        if good.sum() < 4000 or baseline < .60:
            raise ValueError("No independent registration support from actual native PAN and MSI")
        fitted.append({"measurement_shift_row_col_metres":(movement*15).tolist(),
                       "calibration_highpass_correlation": [baseline,camera],"receiver_n":int(good.sum()),
                       "receiver_highpass_correlation": [float(np.corrcoef(p[good],z[good])[0,1]) for z in (q,offset_q)]})
    return fitted


def run(full=False):
    pan = json.loads((EXPANDED_RECEIPTS if full else SAMPLE).read_bytes())["sources"]
    receipts = json.loads((RECEIPT_FULL if full else RECEIPT).read_bytes())["dates"]
    green = acquire_green(receipts,NATIVE)
    measured, unavailable = {}, {}
    for r in receipts:
        if r["status"] == "ok":
            key = ":".join((r["area"],r["day"]))
            try:
                measured[r["day"]] = original_displacement(r,green[key],pan[r["day"]])
                print(r["day"],measured[r["day"]],flush=True)
            except ValueError as problem:
                unavailable[r["day"]] = str(problem)
                print(r["day"],str(problem),flush=True)
    write_json(FULL_OUT if full else OUT,
               {"scope":"direct measured alignment, before scoring any L30 optical receiver", "green_sources":green,
                "folds":measured, "unavailable":unavailable})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all-dates", action="store_true")
    run(cli.parse_args().all_dates)
