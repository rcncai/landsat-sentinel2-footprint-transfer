"""Recover frozen HLS by aligning the actual raw angular asset metadata."""

from datetime import datetime,timezone
from functools import lru_cache
from urllib.parse import urlsplit
import json
import shutil

from affine import Affine
import numpy as np
from pyproj import CRS,Transformer
import rasterio
from rasterio.windows import Window

import hls_v6_native_external as external
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS,ROOT,write_json


ORIGINAL = external.HLS_WINDOWS
CORRECTED = external.EXT/"hls_normalized_geometry"
ANGLES = ("SZA","VZA","SAA","VAA")
ORIGINAL_CROP = external.crop


@lru_cache(maxsize=80)
def same_projected_mapping(a,b):
    ca,cb=CRS.from_wkt(a),CRS.from_wkt(b)
    ea,eb=ca.ellipsoid,cb.ellipsoid
    xy=lambda crs:[x.value for x in crs.coordinate_operation.params]
    return (ca.coordinate_operation.method_name==cb.coordinate_operation.method_name
            and np.allclose(xy(ca),xy(cb),rtol=0,atol=1e-9)
            and np.allclose([ea.semi_major_metre,ea.inverse_flattening],
                            [eb.semi_major_metre,eb.inverse_flattening],rtol=0,atol=1e-8))


def solar_zenith_utc(item,center):
    when=datetime.fromisoformat(item["properties"]["datetime"].replace("Z","+00:00")).astimezone(timezone.utc)
    hour=when.hour+when.minute/60+when.second/3600
    time=2*np.pi/365*(when.timetuple().tm_yday-1+(hour-12)/24)
    equation=229.18*(.000075+.001868*np.cos(time)-.032077*np.sin(time)-.014615*np.cos(2*time)-.040849*np.sin(2*time))
    decl=.006918-.399912*np.cos(time)+.070257*np.sin(time)-.006758*np.cos(2*time)+.000907*np.sin(2*time)-.002697*np.cos(3*time)+.00148*np.sin(3*time)
    local_h=np.deg2rad((hour*60+equation+4*center[0])/4-180)
    lat=np.deg2rad(center[1])
    return float(np.rad2deg(np.arccos(np.clip(np.sin(decl)*np.sin(lat)+np.cos(decl)*np.cos(lat)*np.cos(local_h),-1,1))))


def save_like(path,data,profile):
    pending=path.with_suffix(".part.tif")
    with rasterio.open(pending,"w",**profile) as out:
        out.write(data,1)
    pending.replace(path)


def update(area,day,side,name,item,tokens,*,destination,center,path_root,window_size=160):
    # The measured L30 red crop defines the common recipient grid.
    relative = f"{area}_{day}_{side}_{name}.tif"
    cache=ORIGINAL/relative
    destination=destination/relative
    source=item["assets"][name]["href"]
    row={"side":side,"band":name,"source":source}
    reference = ORIGINAL/f"{area}_{day}_l_B04.tif"
    try:
        source_record=destination.with_suffix(".source.json")
        if not destination.is_file() or not source_record.is_file():
            if not cache.is_file() and not (side=="l" and name in ANGLES):
                original=ORIGINAL_CROP(area,day,side,name,item,tokens,destination=ORIGINAL,
                                       center=center,path_root=path_root,window_size=window_size)
                if original["status"]!="ok":
                    return original
            if not reference.is_file():
                raise ValueError("Missing unchanged L30 B04 georeferencing reference")
            with rasterio.open(reference) as r:
                geom=r.transform,r.crs,r.shape
            if cache.is_file():
                with rasterio.open(cache) as r:
                    if r.shape!=geom[2] or r.transform!=geom[0]:
                        mismatch=np.array(r.transform)-np.array(geom[0])
                        if r.shape!=geom[2] or np.max(abs(mismatch))>1e-7:
                            raise ValueError("Original reflector grid differs")
                    if r.crs!=geom[1] and not same_projected_mapping(r.crs.to_wkt(),geom[1].to_wkt()):
                        raise ValueError("Original CRS and L30 red use different mathematical projections")
                    if r.crs==geom[1] and r.transform==geom[0]:
                        shutil.copyfile(cache,destination)
                    else:
                        save_like(destination,r.read(1),r.profile | {"crs":geom[1],"transform":geom[0]})
                        row["header_normalization"]="WGS84 UTM equivalent"
                    row["unmodified_original_crop_sha256"]=checksum(cache)
            else:
                url=urlsplit(source)
                token=tokens[url.netloc.split(".")[0],url.path.split("/")[1]]
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="23",GDAL_HTTP_CONNECTTIMEOUT="8",
                                  GDAL_HTTP_MULTIRANGE="SERIAL",GDAL_HTTP_MAX_RETRY="1"):
                    with rasterio.open(f"{source}?{token}") as r:
                        if r.shape!=(3660,3660) or tuple(r.res)!=(30.,30.) or r.crs!=geom[1]:
                            raise ValueError("Unexpected native Landsat angle header")
                        source_transform=r.transform
                        reference_window=geom[0]
                        x,y=Transformer.from_crs(4326,geom[1],always_xy=True).transform(*center)
                        chosen=None
                        for correction in (0,-10_000_000):
                            tf=Affine(source_transform.a,source_transform.b,source_transform.c,
                                      source_transform.d,source_transform.e,source_transform.f+correction)
                            col0,row0=(~tf)*(x,y)
                            c,r0=int(np.floor(col0))-window_size//2,int(np.floor(row0))-window_size//2
                            win=Window(c,r0,window_size,window_size)
                            if (tf*Affine.translation(c,r0)).almost_equals(reference_window,precision=1e-7):
                                chosen=correction,win
                                break
                        if chosen is None:
                            raise ValueError("Neither documented UTM northing representation matches the same reflector pixels")
                        correction,win=chosen
                        array=r.read(1,window=win)
                        if array.shape!=geom[2]:
                            raise ValueError("Landsat angle native window does not cover fixed reflectance grid")
                        profile=r.profile | {"height":geom[2][0],"width":geom[2][1],"crs":geom[1],
                                             "transform":geom[0],"compress":"deflate"}
                        for field in ("blockxsize","blockysize","tiled","interleave"):
                            profile.pop(field,None)
                        if name=="SZA":
                            actual=array[(array!=r.nodata)&(array>=0)&(array<=9000)]
                            if len(actual):
                                sun=float(np.median(actual)*.01)
                                expected=solar_zenith_utc(item,center)
                                if abs(sun-expected)>2.5:
                                    raise ValueError("Raw shifted solar angle does not match the independently computed solar angle")
                                row["solar_zenith_measured"]=sun
                                row["solar_zenith_astronomical_check"]=expected
                        row["source_native_northing_metres"]=source_transform.f
                        row["northing_header_correction_metres"]=correction
                        row["original_measurement_values_unchanged"]=True
                save_like(destination,array,profile)
            write_json(destination.with_suffix(".source.json"),row)
        else:
            row = json.loads(source_record.read_bytes())
        return row | {"status":"ok","path":destination.relative_to(path_root).as_posix(),
                      "bytes":destination.stat().st_size,"sha256":checksum(destination)}
    except (OSError,ValueError,KeyError,rasterio.errors.RasterioError) as error:
        return row|{"status":"unavailable","error":type(error).__name__}


def run():
    lock=external.locked()
    first=external.RECEIPTS
    copy=RESULTS/"NATIVE_EXTERNAL_FIRST_ACQUISITION_RECEIPTS.json"
    if first.is_file() and not copy.is_file():
        previous=json.loads(first.read_bytes())
        if len(previous["dates"])!=previous["n_frozen_requests"]:
            raise ValueError("Wait for the first registered acquisition before attempting source metadata recovery")
        shutil.copyfile(first,copy)
        first_score=RESULTS/"NATIVE_EXTERNAL_SCIENTIFIC_RESULTS.json"
        if first_score.is_file():
            shutil.copyfile(first_score,RESULTS/"NATIVE_EXTERNAL_FIRST_SCORING_RECEIPT.json")
    external.HLS_WINDOWS=CORRECTED
    external.crop=update
    external.collect()
    total=json.loads(external.RECEIPTS.read_bytes())
    cases=[]
    for day in total["dates"]:
        angles=[a for a in day.get("layers",[]) if "northing_header_correction_metres" in a]
        cases.append({"area":day["area"],"day":day["day"],"angle_assets":angles,"status":day["status"]})
    write_json(RESULTS/"NATIVE_EXTERNAL_GEOMETRY_RECOVERY.json",
               {"frozen_code_unchanged":True,"freeze_sha256":checksum(external.FROZEN),"cases":cases,
                "pre_registered_extents":list(lock["sites"])})


if __name__=="__main__":
    run()
