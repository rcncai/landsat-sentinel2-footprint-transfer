"""Recover three cloud-limited blind native geometry checks using a wider visible window."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.windows import Window
import requests

from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
import hls_v6_landsat8_c1_c2_native_ties as ties
from hls_v6_landsat8_c1_native_ties_recovery import LOW_SUPPORT
from hls_v6_relief_prospective_screen import LOCK as NOMINATIONS, NATIVE as INITIAL, OUT as QUALITY
from scientific_replay import verify_source


DATA = R6/"relief_prospective_ancillary"/"wide_wrs_visible"
LOCK = RESULTS/"PAN_AREA_RELIEF_WIDE_VISIBLE_RECOVERY_PLAN.json"
OUT = RESULTS/"PAN_AREA_RELIEF_WIDE_VISIBLE_RECOVERY.json"
VISIBLE_SIDE = 320
L1_HALF_M = 5100
QUALIFIED = "actual_independent_native_blue_green_test"


def wide_c1_crop(source, suffix, center):
    name = source["official_collection1_tier1"]
    url = source["google_objects"][suffix]
    with requests.get(url,headers={"Range":"bytes=0-4095"},stream=True,timeout=(8,18)) as reply:
        extent = reply.headers.get("Content-Range","")
        header = reply.raw.read(4096)
        if reply.status_code != 206 or not extent.startswith("bytes 0-4095/") or len(header) != 4096:
            raise ValueError("Expected a real 4096 byte range from the archived PAN or visible source")
        if header[:4] not in (b"II*\x00",b"MM\x00*"):
            raise ValueError("The original C1 metadata is not a TIFF header")
    resolution = 15. if suffix=="B8.TIF" else 30.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="25",
                      GDAL_HTTP_CONNECTTIMEOUT="8",GDAL_HTTP_MAX_RETRY="1",GDAL_HTTP_MULTIRANGE="SERIAL"):
        with rasterio.open(url) as original:
            if original.res != (resolution,resolution) or original.count != 1 or original.dtypes[0]!="uint16":
                raise ValueError("The original instrument support or encoding changed")
            x,y = Transformer.from_crs(4326,original.crs,always_xy=True).transform(*center)
            row,col = original.index(x,y)
            half = int(L1_HALF_M/resolution)
            roi = Window(col-half,row-half,2*half,2*half)
            if roi!=roi.intersection(Window(0,0,original.width,original.height)):
                raise ValueError("The initial L1 scene cannot contain the requested wider auxiliary coverage")
            sampled = original.read(1,window=roi)
            native = (sampled.shape,original.window_transform(roi),original.crs)
            data = {"original_shape":original.shape,"original_grid_affine":list(original.transform)[:6]}
    path = DATA/f"{name}_{suffix}"
    temp = path.with_suffix(".part.tif")
    with rasterio.open(temp,"w",driver="GTiff",count=1,width=sampled.shape[1],height=sampled.shape[0],dtype=sampled.dtype,
                       crs=native[2],transform=native[1],nodata=0,compress="deflate") as store:
        store.write(sampled,1)
    temp.replace(path)
    return sampled,native,data | {"native_resolution_m":resolution,"window":list(roi.flatten()),"original_total_bytes":int(extent.split("/")[-1]),
                                  "path":path.relative_to(ROOT).as_posix(),"sha256":checksum(path),"url":url,
                                  "first_4096_source_bytes_sha256":sha256(header).hexdigest(),"valid_raw_dn":int(np.count_nonzero(sampled))}


def run():
    if OUT.is_file():
        raise FileExistsError(OUT)
    incoming = read(INITIAL)
    verify_source(QUALITY,incoming["ancillary_sha256"])
    rows = {(a["area"],a["day"]):a for a in read(QUALITY)["records"]}
    chosen = [r for r in incoming["records"] if r.get("reason")==LOW_SUPPORT]
    if len(chosen)!=3:
        raise ValueError("This bounded recovery requires the three published inadequate-support dates")
    centers = read(NOMINATIONS)["new_regions"]
    declared = {"scope":"Widen only same-acquisition 30 m blue, green and quality used for blind C1-to-C2 geometry. Keep primary HLS reception and all admission counts fixed.",
                "prior_sha256":checksum(INITIAL),"n_source_optical_red_or_nir":0,"visible_side_pixels":VISIBLE_SIDE,
                "original_C1_half_extent_metres":L1_HALF_M,"dates":[[r["area"],r["day"]] for r in chosen]}
    if LOCK.is_file() and declared!=read(LOCK):
        raise ValueError("The recorded blind geometry recovery changed")
    if not LOCK.exists():
        write_json(LOCK,declared)
    (DATA/"stac").mkdir(parents=True,exist_ok=True)
    original_crop = ties.crop

    def c2_window(*a,**k):
        return original_crop(*a,**(k | {"window_size":VISIBLE_SIDE,"destination":DATA}))

    def read_one(previous):
        key = previous["area"],previous["day"]
        try:
            result = ties.align_blind(rows[key],centers[key[0]])
        except (OSError,KeyError,ValueError,requests.RequestException) as error:
            reason = str(error)[:145] if type(error)==ValueError else type(error).__name__
            result = previous | {"wider_blind_geometry_reason":reason}
        print(*key,result["status"],result.get("wider_blind_geometry_reason",""),flush=True)
        return result

    with patch.multiple(ties,crop=c2_window,DATA=DATA), patch.multiple(ties.earlier,native_crop=wide_c1_crop,DATA=DATA), \
            patch.object(ties.official,"STAC_RECORDS",DATA/"stac"), ThreadPoolExecutor(max_workers=3) as pool:
        recovered = list(pool.map(read_one,chosen))
    index = {(a["area"],a["day"]):a for a in incoming["records"]+recovered}
    after = sorted(index.values(),key=lambda r:(r["area"],r["day"]))
    counts = {k:sum(r["area"]==k and r["status"]==QUALIFIED for r in after) for k in centers}
    write_json(OUT,{"geometry_plan_sha256":checksum(LOCK),"original_receipt_sha256":checksum(INITIAL),"ancillary_sha256":checksum(QUALITY),
                    "script_sha256":checksum(Path(__file__)),"target_red_or_nir_values_opened":0,
                    "n_verified_native_source_cases":counts,"records":after})
    print(counts,flush=True)


if __name__=="__main__":
    run()
