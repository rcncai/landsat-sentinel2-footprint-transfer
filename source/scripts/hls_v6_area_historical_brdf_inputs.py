"""Acquire nearby same-sensor HLS angle windows for independent BRDF diagnostics."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from urllib.parse import urlsplit

import numpy as np
import rasterio
import requests
from rasterio.transform import array_bounds
from rasterio.windows import from_bounds

import hls_v6_area_pan_scope as illumination
import hls_v6_area_temporal_headroom as sources
from hls_v5_products import checksum
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import R6, RESULTS, ROOT, timestamp_id, write_json
from hls_v6_pareto_case import asset
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_HISTORICAL_MSI_BRDF_INPUTS.json"
DATA = R6 / "msi_brdf_context"
BANDS = ("B8A", "VZA", "VAA", "SZA", "SAA", "Fmask")
REQUIRED = 5
LOOKAROUND_DAYS = 16
NODATA = -99999


def inputs():
    catalogue=defaultdict(dict)
    for path in R6.glob("stac_band_blend_*.json"):
        region=path.stem.split("_",4)[4]
        for x in json.loads(path.read_bytes())["records"]:
            if x["collection"]=="hls2-s30":
                catalogue[region][x["id"]] = x
    by_area=defaultdict(list)
    for title, sha, cases, geom, rows in sources.panels():
        for r in rows:
            if not r["overlap_folds"]:
                continue
            key=r["site"],r["day"]
            observed=cases[key]
            current=date.fromisoformat(r["day"])
            tile=observed["sentinel"].split(".")[2]
            selected={}
            for x in catalogue[r["area"]].values():
                when=timestamp_id(x).date()
                offset=(when-current).days
                cloud=x["properties"]["eo:cloud_cover"]
                if x["id"].split(".")[2]!=tile or not 0<abs(offset)<=LOOKAROUND_DAYS or cloud>65:
                    continue
                if not set(BANDS)<=x["assets"].keys() or x["properties"]["platform"] not in ("sentinel-2a","sentinel-2b"):
                    continue
                if when not in selected or (cloud,x["id"]) < (selected[when]["properties"]["eo:cloud_cover"],selected[when]["id"]):
                    selected[when]=x
            if len(selected)>=REQUIRED and min(selected)<current<max(selected):
                by_area[r["area"]].append((r["day"],observed,[(d,x) for d,x in sorted(selected.items())],sha))
    parent=json.loads(illumination.OUT.read_bytes())
    high={(r["area"],r["day"]) for r in parent["rows"]
          if r["relative_discrepancy_scope_indicator"]>parent["prior_hls_nominal_relative_difference"]}
    picked={}
    for region, items in by_area.items():
        for entry in items:
            key=(region,entry[0])
            if key in high:
                picked[key]=entry
        primary=max(items,key=lambda entry:(len(entry[2]),entry[0]))
        picked[region,primary[0]]=primary
    return picked


def account(href):
    u=urlsplit(href)
    return u.netloc.split(".")[0],u.path.split("/")[1]


def signed_credentials(jobs):
    roots={account(x["assets"][b]["href"]) for (_,_,rows,_) in jobs.values() for _,x in rows for b in BANDS}
    tokens={}
    for k in sorted(roots):
        with requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{k[0]}/{k[1]}",timeout=(8,16)) as reply:
            reply.raise_for_status()
            tokens[k]=reply.json()["token"]
    return tokens


def download(area, refday, frame, days, x, tokens):
    tag=timestamp_id(x)
    path=DATA/f"{area}_{refday}_nearby_{tag:%Y%m%dT%H%M}.tif"
    info={"area":area,"anchor_date":refday,"context_date":days.isoformat(),"delta_days":(days-date.fromisoformat(refday)).days,
          "acquisition":x["id"],"platform":x["properties"]["platform"],
          "original_unsigned_assets":{k:x["assets"][k]["href"] for k in BANDS}}
    try:
        if not path.is_file():
            a=[]
            shape,transform,crs=frame
            bbox=array_bounds(*shape,transform)
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="22",GDAL_HTTP_CONNECTTIMEOUT="8",
                              GDAL_HTTP_MAX_RETRY="1",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
                for band in BANDS:
                    href=x["assets"][band]["href"]
                    with rasterio.open(f"{href}?{tokens[account(href)]}") as image:
                        if crs!=image.crs and not same_projected_mapping(crs.to_wkt(),image.crs.to_wkt()):
                            raise ValueError("Historical scene changed the fixed tile projection")
                        request=from_bounds(*bbox,transform=image.transform).round_offsets().round_lengths()
                        if (request.height,request.width)!=shape or not image.window_transform(request).almost_equals(transform):
                            raise ValueError("Historical scene introduced a different 30 m pixel origin")
                        a.append(image.read(1,window=request,masked=True).astype(np.int32).filled(NODATA))
            temp=path.with_suffix(".part.tif")
            with rasterio.open(temp,"w",driver="GTiff",height=shape[0],width=shape[1],count=len(BANDS),nodata=NODATA,
                               dtype="int32",crs=crs,transform=transform,compress="deflate") as output:
                output.write(np.stack(a))
                output.descriptions=BANDS
            temp.replace(path)
        return info | {"status":"ok","path":path.relative_to(ROOT).as_posix(),"sha256":checksum(path),"bytes":path.stat().st_size}
    except (OSError,ValueError,rasterio.errors.RasterioError) as fault:
        return info | {"status":"unavailable","error":type(fault).__name__}


def run():
    targets=inputs()
    tokens=signed_credentials(targets)
    DATA.mkdir(exist_ok=True)
    observations={}
    with ThreadPoolExecutor(max_workers=9) as pool:
        futures={}
        for (area,stamp),(day,case,history,digest) in targets.items():
            if day!=stamp:
                raise ValueError("The context study anchor moved")
            _, frame=asset(case["layers"],"s","B8A")
            futures[area,day]=(digest,[pool.submit(download,area,day,frame,d,x,tokens) for d,x in history])
        for (area,day),(frozen,items) in futures.items():
            result=[f.result() for f in items]
            observations[area+":"+day]={"source_study_sha256":frozen,"context":result}
            print(area,day,sum(r["status"]=="ok" for r in result),"/",len(result),flush=True)
    write_json(OUT,{"scope":"retrospective diagnostic on previously opened target area; independently acquired S30 history only",
                    "other_sensor_target_values_used_for_collection":False,"nearby_calendar_days":LOOKAROUND_DAYS,
                    "logged_band_order":BANDS,"observations":observations})


if __name__=="__main__":
    run()
