"""Test physical Landsat sampling on independent native 10 m Sentinel red measurements."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import openpyxl
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds, Window
from scipy.ndimage import convolve, gaussian_filter
import requests
from shapely.geometry import Point, shape

from hls_v5_bandpass import ndvi, SHIFTS
from hls_v5_products import checksum
from hls_v6_atmosphere import CANDIDATES, path_for, scene_inputs, signed, tokens, normal_factor
from hls_v6_inputs import R6, RESULTS, ROOT, STAC, write_json
from hls_v6_multiband import core_support, read_native
from scientific_replay import verify_source


NATIVE = R6 / "spatial_response"
LSF = R6 / "usgs_oli_prelaunch_lsf.xlsx"
LSF_SOURCE = "https://www.usgs.gov/landsat-missions/spatial-performance-landsat-8-instruments"
MSI_MTF_B4 = {"Sentinel-2A":(.31,.24),"Sentinel-2B":(.34,.21)}
MSI_MTF_SOURCE = "https://sentiwiki.copernicus.eu/__attachments/1673423/OMPC.CS.DQR.001.03-2025%20-%20MSI%20L1C%20DQR%20April%202025%20-%20110.0.pdf"


def source_name(p):
    return f"{p['area']}_{p['day']}"


def original_landsat(p, *, center=None, directory=NATIVE):
    q = directory / f"{source_name(p)}_landsat_stac.json"
    if q.is_file():
        return json.loads(q.read_bytes())
    x,y = CANDIDATES[p["area"]][0] if center is None else center
    day = p["day"]
    stamp = pd.to_datetime(p["landsat"].split(".")[3], format="%Y%jT%H%M%S", utc=True)
    params = {"collections":"landsat-c2-l2","limit":25,"bbox":f"{x-.025},{y-.025},{x+.025},{y+.025}",
              "datetime":f"{day}T00:00:00Z/{day}T23:59:59Z"}
    catalog = directory/f"catalog_{source_name(p)}.json"
    if catalog.is_file():
        records = json.loads(catalog.read_bytes())["features"]
    else:
        with requests.get(STAC,params=params,timeout=(9,25)) as response:
            response.raise_for_status()
            records = response.json()["features"]
    tag_path = directory/f"hls_tags_{source_name(p)}.json"
    tag = json.loads(tag_path.read_bytes())["tags"]
    # HLS may start at the adjacent WRS row; verify the row against the actual mosaic source tags.
    authorized_rows = {(item.split("_")[2],item.split("_")[3])
                       for item in tag["LANDSAT_PRODUCT_ID"].split("; ")}
    suitable = [n for n in records if n["properties"]["platform"]==p["landsat_platform"]
                and shape(n["geometry"]).covers(Point(x,y))
                and n["properties"].get("landsat:collection_category")=="T1"
                and tuple(n["id"].split("_")[2:4]) in authorized_rows
                and abs((pd.Timestamp(n["properties"]["datetime"])-stamp).total_seconds())<30]
    if not suitable:
        raise ValueError(f"No uniquely time-matched native {p['landsat_platform']} for {source_name(p)}")
    item = min(suitable,key=lambda n:(abs((pd.Timestamp(n["properties"]["datetime"])-stamp).total_seconds()),n["id"]))
    write_json(q,item)
    return item


def cut_sentinel(p, item, credential, grid, band="B04", *, directory=NATIVE):
    label = "R_10m" if band=="B04" else f"{band}_native"
    path = directory/f"{source_name(p)}_sentinel_{label}.tif"
    uri = item["assets"][band]["href"]
    if not path.is_file():
        address = signed(uri,credential)
        for attempt in range(3):
            try:
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="28",
                                  GDAL_HTTP_CONNECTTIMEOUT="8",GDAL_HTTP_MAX_RETRY="1",GDAL_HTTP_RETRY_DELAY="1",
                                  GDAL_HTTP_MULTIRANGE="SERIAL",CPL_VSIL_CURL_CHUNK_SIZE="32768",
                                  CPL_VSIL_CURL_NON_CACHED=address,CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
                    with rasterio.open(address) as f:
                        bounds = transform_bounds(grid[2],f.crs,*array_bounds(*grid[0],grid[1]))
                        w = from_bounds(bounds[0]-180,bounds[1]-180,bounds[2]+180,bounds[3]+180,transform=f.transform)
                        x,y = int(np.floor(w.col_off)),int(np.floor(w.row_off))
                        win = Window(x,y,int(np.ceil(w.col_off+w.width))-x,int(np.ceil(w.row_off+w.height))-y)
                        win = win.intersection(Window(0,0,f.width,f.height))
                        arr = f.read(1,window=win)
                        out = f.window_transform(win),f.crs
                break
            except (OSError,rasterio.errors.RasterioError):
                if attempt==2:
                    raise IOError(f"Native Sentinel source window failed in {source_name(p)} {band}") from None
        temporary = path.with_suffix(".part.tif")
        with rasterio.open(temporary,"w",driver="GTiff",height=arr.shape[0],width=arr.shape[1],count=1,
                           dtype=arr.dtype,nodata=0,transform=out[0],crs=out[1],compress="deflate") as out_file:
            out_file.write(arr,1)
        temporary.replace(path)
    return {"source":uri,"path":path.relative_to(ROOT).as_posix(),"sha256":checksum(path),"bytes":path.stat().st_size}


def collect():
    NATIVE.mkdir(exist_ok=True)
    pairs = [p for p in scene_inputs() if p["landsat_platform"]=="landsat-8"]
    source = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    lookup = {(m["area"],m["day"]):m for m in source if m["status"]=="ok"}
    sentinel = {source_name(p):json.loads(path_for(p,"stac.json").read_bytes()) for p in pairs}
    key = tokens(sentinel.values())
    def one(p):
        l = original_landsat(p)
        m = lookup[p["area"],p["day"]]
        x = next(a for a in p["layers"] if a["side"]=="s" and a["band"]=="B04")
        with rasterio.open(ROOT/x["path"]) as f:
            proxy = cut_sentinel(p,sentinel[source_name(p)],key,(f.shape,f.transform,f.crs))
        return {"area":p["area"],"date":p["day"],"landsat_hls":p["landsat"],"landsat_c2":l["id"],
                "sentinel_hls":p["sentinel"],"sentinel_l2a":m["alt_sentinel"],"quantization":m["native_scale"],
                "native_wrs_transform":l["properties"]["proj:transform"],"native_wrs_shape":l["properties"]["proj:shape"],
                "native_wrs_epsg":l["properties"]["proj:epsg"],"source_10m":proxy}
    with ThreadPoolExecutor(max_workers=4) as pool:
        file = list(pool.map(one,pairs))
    write_json(RESULTS/"physical_sampling_receipts.json",{"lsf_source":LSF_SOURCE,"lsf_sha256":checksum(LSF),"pairs":file})
    for value in file:
        print(value["area"],value["date"],value["landsat_c2"],value["source_10m"]["bytes"],flush=True)


def spread():
    sheet = openpyxl.load_workbook(LSF,data_only=True,read_only=True)["OLI PSF Summary"]
    whole = list(sheet.values)
    assert (whole[1][1],whole[1][5],whole[1][15],whole[1][19])==("meters","B4","meters","B4")
    rows = [r for r in whole[2:] if all(isinstance(r[i],(int,float)) for i in (1,5,15,19))]
    xy = np.asarray([[r[i] for i in (1,5,15,19)] for r in rows])
    assert np.all(np.diff(xy[:,0])>0) and np.all(np.diff(xy[:,2])>0)
    return xy


def kernel(lsf,bearing):
    steps = np.arange(-110,111,10,dtype=float)
    east,north = np.meshgrid(steps,steps)
    angle = np.deg2rad(bearing)
    values = np.zeros(east.shape)
    for sub_x in (-4,-2,0,2,4):
        for sub_y in (-4,-2,0,2,4):
            x,y = east+sub_x,north+sub_y
            across = x*np.cos(angle)+y*np.sin(angle)
            along = -x*np.sin(angle)+y*np.cos(angle)
            values += (np.interp(across,lsf[:,0],np.maximum(lsf[:,1],0),left=0,right=0)
                       *np.interp(along,lsf[:,2],np.maximum(lsf[:,3],0),left=0,right=0))
    return values/values.sum()


def relative_kernel(oli, sensor, bearing, account_for_resampling):
    """Constrain the incremental blur using measured native MSI red MTF."""
    frequencies = np.fft.fftfreq(oli.shape[0],d=10)
    fx,fy = np.meshgrid(frequencies,frequencies)
    angle = np.deg2rad(bearing)
    across = fx*np.cos(angle)+fy*np.sin(angle)
    along = -fx*np.sin(angle)+fy*np.cos(angle)
    m_across,m_along = MSI_MTF_B4[sensor]
    msi_mtf = np.exp(np.log(m_across)*(across/.05)**2 + np.log(m_along)*(along/.05)**2)
    if account_for_resampling:
        msi_mtf *= np.sinc(fx*10)**2*np.sinc(fy*10)**2
    transfer = np.fft.fft2(np.fft.ifftshift(oli))/np.maximum(msi_mtf,.25)
    physical = np.maximum(np.fft.fftshift(np.fft.ifft2(transfer).real),0)
    return physical/physical.sum()


def apply_kernel(values, k):
    valid = np.isfinite(values)
    extent = convolve(valid.astype(float),k,mode="constant")
    weighted = convolve(np.where(valid,values,0),k,mode="constant")
    return np.divide(weighted,extent,out=np.full_like(weighted,np.nan),where=extent>.995)


def remap(v, src_transform, src_crs, shape, dst_transform, dst_crs, algorithm):
    new = np.full(shape,np.nan,dtype=np.float64)
    reproject(v,new,src_transform=src_transform,src_crs=src_crs,src_nodata=np.nan,
              dst_transform=dst_transform,dst_crs=dst_crs,dst_nodata=np.nan,resampling=algorithm)
    return new


def matched_wrs(r, grid, raw, footprint):
    new_shape, new_transform, new_crs = grid
    old_crs = CRS.from_epsg(r["native_wrs_epsg"])
    wk = Affine(*r["native_wrs_transform"][:6])
    bbox = transform_bounds(new_crs,old_crs,*array_bounds(*new_shape,new_transform))
    w = from_bounds(bbox[0]-120,bbox[1]-120,bbox[2]+120,bbox[3]+120,transform=wk)
    c,y = int(np.floor(w.col_off)),int(np.floor(w.row_off))
    shape = int(np.ceil(w.row_off+w.height))-y,int(np.ceil(w.col_off+w.width))-c
    wt = wk*Affine.translation(c,y)
    raster,transform,crs = raw
    synt = remap(footprint,transform,crs,shape,wt,old_crs,Resampling.bilinear)
    return remap(synt,wt,old_crs,new_shape,new_transform,new_crs,Resampling.cubic)


def score():
    receipt = json.loads((RESULTS/"physical_sampling_receipts.json").read_bytes())
    verify_source(LSF,receipt["lsf_sha256"])
    reference = {(p["area"],p["day"]):p for p in scene_inputs()}
    results = []
    response = spread()
    for r in receipt["pairs"]:
        p = reference[r["area"],r["date"]]
        a,grid,_ = read_native(p)
        path = ROOT/r["source_10m"]["path"]
        verify_source(path,r["source_10m"]["sha256"])
        with rasterio.open(path) as f:
            dn = f.read(1)
            t,crs = f.transform,f.crs
            assert t.a==10 and t.e==-10
        q = r["quantization"]
        value = np.where(dn>0,(dn.astype(float)+q["offsets"]["B04"])/q["reflectance"],np.nan)
        raw = value,t,crs
        official_operator = remap(value,t,crs,*grid,Resampling.average)
        instrument = "Sentinel-2A" if p["sentinel_platform"]=="sentinel-2a" else "Sentinel-2B"
        psf = kernel(response,13)
        relative = relative_kernel(psf,instrument,13,False)
        relative_extra = relative_kernel(psf,instrument,13,True)
        physical = matched_wrs(r,grid,raw,apply_kernel(value,psf))
        relative_msi = matched_wrs(r,grid,raw,apply_kernel(value,relative))
        relative_msi_and_map = matched_wrs(r,grid,raw,apply_kernel(value,relative_extra))
        geometric_only = matched_wrs(r,grid,raw,value)
        good,_,_ = core_support(a)
        good &= np.logical_and.reduce([np.isfinite(v) for v in (physical,relative_msi,relative_msi_and_map,
                                                                 geometric_only,official_operator)])
        sr,sn = (a["s",code] for code in ("B04","B8A"))
        lr,ln = (a["l",code] for code in ("B04","B05"))
        scale = SHIFTS[instrument][0][0]*normal_factor(a,"B04")
        masked = np.where(np.isfinite(sr),sr,0)
        amount = gaussian_filter(np.isfinite(sr).astype(float),.5)
        ordinary = np.divide(gaussian_filter(masked,.5),amount,out=np.full_like(sr,np.nan),where=amount>.995)
        options = {
            "official":sr, "ordinary_30m_gaussian":ordinary,
            "10m_grid_transport_without_psf":sr+scale*(geometric_only-official_operator),
            "10m_oli_physical_footprint":sr+scale*(physical-official_operator),
            "10m_relative_oli_msi_footprint":sr+scale*(relative_msi-official_operator),
            "10m_relative_oli_msi_and_resample_footprint":sr+scale*(relative_msi_and_map-official_operator),
        }
        good &= np.isfinite(ordinary)
        truth = ndvi(lr,ln)
        if good.sum()<100:
            continue
        assess = {k:{"ndvi_mae":float(np.abs(ndvi(v,sn)[good]-truth[good]).mean()),
                     "red_mae":float(np.abs(v[good]-lr[good]).mean())} for k,v in options.items()}
        red_adjustment = (options["10m_oli_physical_footprint"]-sr)[good]
        useful = (lr-sr)[good]
        out = {"area":r["area"],"date":r["date"],"pixels":int(good.sum()),"scores":assess,
               "speckle_correction_mae":float(np.abs(red_adjustment).mean()),
               "adjustment_to_needed_correlation":float(np.corrcoef(red_adjustment,useful)[0,1])}
        results.append(out)
        print(out["area"],out["date"],{k:round(v["ndvi_mae"],6) for k,v in assess.items()},flush=True)
    mean = {name:{m:float(np.mean([row["scores"][name][m] for row in results])) for m in ("ndvi_mae","red_mae")}
            for name in results[0]["scores"]}
    write_json(RESULTS/"physical_sampling_development_results.json",
               {"model":"measured OLI B4 response on 10 m Sentinel + native WRS intermediate cubic transfer",
                "relative_model_measurement_source":MSI_MTF_SOURCE,
                "limits":"13 degree projection approximation; Gaussian native MSI MTF through measured Nyquist. "
                         "Relative operator is gain-limited and spatially nonnegative.",
                "equal_date":mean,"cases":results})
    print(json.dumps(mean,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("collect","score"))
    collect() if parser.parse_args().mode=="collect" else score()
