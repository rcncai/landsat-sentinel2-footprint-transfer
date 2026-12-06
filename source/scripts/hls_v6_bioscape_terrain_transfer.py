"""Test actual differential illumination transfer with an operational 30 m terrain source."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds, Window

from hls_v5_products import checksum
from hls_v6_airborne_response_score import hls_numbers, index_values, measure
from hls_v6_bioscape_geometry_attribution import OUTPUT as ATTRIBUTION, PIXELS, trial_raster
from hls_v6_bioscape_hls_witness import HLS, VEGETATION_FILES, read, receipt
from hls_v6_bioscape_native_transfer import SCORES as NATIVE_TRIAL
from hls_v6_bioscape_observables import FOLDER, OUT, incidence
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset, write_raster
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


DEM_BASE = "https://copernicus-dem-30m.s3.amazonaws.com/"
TERRAIN = OUT/"BIOSCAPE_GLO30_SOURCE_RECEIPTS.json"
LOCK = OUT/"BIOSCAPE_SATELLITE_TERRAIN_TRANSPORT_LOCK.json"
OUTPUT = OUT/"BIOSCAPE_ACTUAL_SATELLITE_TERRAIN_TRANSPORT.json"


def records():
    return [a for f in (HLS,VEGETATION_FILES[2]) for a in read(f)["records"]]


def lock():
    manifest = {"scope":"Post-open physical product diagnostic on three Cape windows on one date; independent direction/terrain evidence motivated the transfer",
                "candidate":"After 20 m B8A conservation, multiply output S30 red and narrow NIR by the ratio of Landsat and MSI relative direct-beam terrain illumination. Apply the same correction to the unmodified S30 as a matched control, mask unstable geometry.",
                "data":"Public Copernicus DEM GLO-30, original L30 and S30 solar zenith/azimuth. No aircraft slope, target reflectance fit or tuneable parameter in the transfer.",
                "coverage":"Both relative incidence terms >0.35, local terrain slope <=50 deg, native registered spectral support, no extrapolation to shaded terrain.",
                "reports":"Both original L30 and geometrically aligned independent aircraft under a common target solar geometry. Prior aircraft NDVI 0.45–0.90 gate; all and slope >=20 deg records also disclosed.",
                "input_sha256":{x.relative_to(ROOT).as_posix():checksum(x) for x in (ATTRIBUTION,PIXELS,NATIVE_TRIAL,HLS,VEGETATION_FILES[2],Path(__file__))}}
    if LOCK.exists():
        if manifest != read(LOCK):
            raise ValueError("The declared terrain transport trial or antecedent evidence changed")
    else:
        write_json(LOCK,manifest)


def tile_name(x,y):
    east, north = int(np.floor(x)),int(np.floor(y))
    longitude = f"{'E' if east>=0 else 'W'}{abs(east):03d}"
    latitude = f"{'N' if north>=0 else 'S'}{abs(north):02d}"
    return f"Copernicus_DSM_COG_10_{latitude}_00_{longitude}_00_DEM"


def capture_dem(row):
    name,point = row["identifier"],row["center"]
    frame = asset(row["layers"],"l","B04")[1]
    tile = tile_name(*point)
    url = f"{DEM_BASE}{tile}/{tile}.tif"
    output = FOLDER/f"{name}_original_glo30.tif"
    if not output.exists():
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="20",GDAL_HTTP_MAX_RETRY="1"):
            with rasterio.open(url) as dem:
                bounds = transform_bounds(frame[2],dem.crs,*array_bounds(*frame[0],frame[1]))
                original = from_bounds(*bounds,transform=dem.transform)
                x,y = np.floor([original.col_off,original.row_off]).astype(int)-12
                right,bottom = np.ceil([original.col_off+original.width,original.row_off+original.height]).astype(int)+12
                target = Window(x,y,right-x,bottom-y).intersection(Window(0,0,dem.width,dem.height))
                pixels = dem.read(1,window=target)
                profile = {"driver":"GTiff","count":1,"height":pixels.shape[0],"width":pixels.shape[1],"dtype":pixels.dtype,
                           "crs":dem.crs,"transform":dem.window_transform(target),"nodata":dem.nodata,"compress":"deflate"}
                temp = output.with_suffix(".part.tif")
                with rasterio.open(temp,"w",**profile) as store:
                    store.write(pixels,1)
                temp.replace(output)
    return {"identifier":name,"open_source":url,**receipt(output)}


def capture():
    lock()
    with ThreadPoolExecutor(max_workers=3) as pool:
        scenes = list(pool.map(capture_dem,records()))
    write_json(TERRAIN,{"source_document":"https://registry.opendata.aws/copernicus-dem/","lock_sha256":checksum(LOCK),"scenes":scenes})


def relief(file, frame):
    local = ROOT/file["path"]
    verify_source(local,file["sha256"])
    with rasterio.open(local) as valid:
        heights = valid.read(1,masked=True).astype(float).filled(np.nan)
        dem = remap(heights,valid.transform,valid.crs,*frame,Resampling.bilinear)
    dy,dx = np.gradient(dem,30.)
    slope = np.degrees(np.arctan(np.hypot(dx,dy)))
    aspect = np.degrees(np.arctan2(-dx,dy))%360.
    return slope,aspect


def ratio(hls, slope, aspect):
    illum = {}
    for platform in ("l","s"):
        zenith = asset(hls["layers"],platform,"SZA")[0]*.01
        azimuth = asset(hls["layers"],platform,"SAA")[0]*.01
        illum[platform] = incidence(zenith,azimuth,slope,aspect)/np.cos(np.deg2rad(zenith))
    ok = np.logical_and.reduce([(q>.35)&np.isfinite(q) for q in illum.values()]) & (slope<=50.)
    return np.divide(illum["l"],illum["s"],out=np.full_like(slope,np.nan),where=ok)


def shifted(stacked, multiplier):
    return index_values(stacked[...,0]*multiplier,stacked[...,1]*multiplier)


def case_score(row, surface, table, previous):
    base, clear, grid, _ = hls_numbers(row)
    observed = trial_raster(previous,base["s"],grid)
    slope,aspect = relief(surface,grid)
    change = ratio(row,slope,aspect)
    east,cols = table["row"].to_numpy(),table["column"].to_numpy()
    original = np.zeros(grid[0],dtype=bool)
    original[east,cols] = True
    independent = np.full_like(base["s"],np.nan)
    label = "s30_green_registration_and_both_angular_terms"
    independent[east,cols] = index_values(table[f"{label}_red"].to_numpy(),table[f"{label}_nir"].to_numpy())
    check = clear & original & np.isfinite(change) & np.isfinite(observed).all(axis=-1)
    veg = np.zeros(grid[0],dtype=bool)
    veg[east,cols] = table.vegetation.to_numpy()==1
    support = {"all":check,"vegetation":check&veg,"steep_vegetation":check&veg&(slope>=20.)}
    affine = {"official_s30":base["s"],"b08_detail":observed,"terrain_transfer_only":shifted(base["s"],change),
              "b08_detail_plus_terrain_transfer":shifted(observed,change)}
    truths = {"l30":base["l"],"independent_airborne_reference":independent}
    scores = {r:{k:{q:measure(f,v,g) for q,g in support.items()} for k,f in affine.items()} for r,v in truths.items()}
    name = row["identifier"]
    named = ("GLO30 slope degrees","Relative illumination scale","HLS L30 narrow NIR","Independent aircraft directional adjustment",
             "Official HLS S30 narrow NIR","B08 detail narrow NIR","Only terrain adjusted narrow NIR","Details and terrain adjusted narrow NIR")
    cube = np.stack((slope,change,base["l"][...,1],independent[...,1],*(v[...,1] for v in affine.values())))
    output = write_raster(OUT/f"{name}_terrain_transport_pilot.tif",grid,np.where(check[None,...],cube,-9999.),named,"float64")
    return {"identifier":name,"scores":scores,"common_valid_cells":int(check.sum()),"slope_median":float(np.median(slope[check])),
            "scale_10_50_90_percentile":np.nanpercentile(change[check],[10,50,90]).tolist(),"raster":output}


def score():
    import pandas as pd

    config = read(TERRAIN)
    verify_source(LOCK,config["lock_sha256"])
    for name,h in read(LOCK)["input_sha256"].items():
        verify_source(ROOT/name,h)
    dem = {r["identifier"]:r for r in config["scenes"]}
    data = pd.read_csv(PIXELS)
    products = {r["identifier"]:r for r in read(NATIVE_TRIAL)["records"]}
    output = []
    for row in records():
        k = row["identifier"]
        output.append(case_score(row,dem[k],data[data.case==k],products[k]))
        print(k,output[-1]["common_valid_cells"],flush=True)
    write_json(OUTPUT,{"source_manifest_sha256":checksum(TERRAIN),"scope":"One-day terrain product pilot, no fitting, competing official and same support details-only products. Independent reference is directionally corrected exploratory measurement.","cases":output})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("capture","score"))
    stages = {"capture":capture,"score":score}
    stages[parser.parse_args().stage]()
