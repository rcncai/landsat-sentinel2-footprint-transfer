"""Verify local USGS Landsat Level-1 PAN files against the registered blind scene list."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds as window_from_bounds

import hls_v6_area_prospective_plan as plan
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pareto_case import write_raster
from scientific_replay import verify_source


OUTPUT = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_PAN_INTAKE.json"
DEST = R6 / "prospective_geometry_registered" / "pan"
DEFAULT_INCOMING = R6 / "prospective_pan_incoming"
N = 660
NODATA = -9999.


def official_metadata(path, scene):
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip()] = value.strip().strip('"')
    if (values.get("LANDSAT_PRODUCT_ID")!=scene["landsat_level1_scene"]
            or values.get("FILE_NAME_BAND_8","").casefold()!=scene["b8_expected_filename"].casefold()):
        raise ValueError("Product or Band 8 identity in the original MTL is different from the preregistration")
    multiplier, addend, elevation = (float(values[k]) for k in
                                     ("REFLECTANCE_MULT_BAND_8","REFLECTANCE_ADD_BAND_8","SUN_ELEVATION"))
    if not all(math.isfinite(v) for v in (multiplier,addend,elevation)) or multiplier<=0. or not 0.<elevation<=90.:
        raise ValueError("Invalid official B8 reflectance scaling or sun elevation")
    return {"reflectance_mult_band_8":multiplier,"reflectance_add_band_8":addend,"sun_elevation":elevation}


def render_band(path, coefficients, scene):
    crs = CRS.from_epsg(scene["pan_epsg"])
    transform = from_bounds(*scene["pan_bbox"],width=N,height=N)
    with rasterio.open(path) as image:
        if (image.count!=1 or image.dtypes!=("uint16",) or image.res!=(15.,15.)
                or not image.crs or not image.crs.is_projected):
            raise ValueError("Landsat C2 B8 must be a single-band, 15 m, uint16 projected DN raster")
        bounds = transform_bounds(crs,image.crs,*scene["source_clip_bbox"],densify_pts=21)
        window = window_from_bounds(*bounds,transform=image.transform)
        first_col, first_row = math.floor(window.col_off),math.floor(window.row_off)
        last_col, last_row = math.ceil(window.col_off+window.width),math.ceil(window.row_off+window.height)
        clipped = Window(first_col,first_row,last_col-first_col,last_row-first_row).intersection(Window(0,0,image.width,image.height))
        values = image.read(1,window=clipped,masked=True)
        missing = np.ma.getmaskarray(values) | (values.data==0)
        factor = math.sin(math.radians(coefficients["sun_elevation"]))
        toa = (values.data.astype(float)*coefficients["reflectance_mult_band_8"]+coefficients["reflectance_add_band_8"])/factor
        observed = np.where(missing,NODATA,toa)
        canvas = np.full((N,N),NODATA)
        reproject(observed,canvas,src_transform=image.window_transform(clipped),src_crs=image.crs,src_nodata=NODATA,
                  dst_transform=transform,dst_crs=crs,dst_nodata=NODATA,resampling=Resampling.cubic)
        original_grid = {"epsg":image.crs.to_epsg(),"source_crop_column_row_width_height":list(clipped.flatten()),
                         "source_crop_affine":list(image.window_transform(clipped))[:6]}
    good = np.isfinite(canvas)&(canvas>0.)
    if not good.any():
        raise ValueError("No positive apparent reflectance exists on the requested PAN window")
    scaled = np.where(good, np.clip(np.rint(canvas*10000.),1.,32767.),NODATA)
    return scaled,((N,N),transform,crs),original_grid,float(good.mean())


def source_inputs(directory, expected):
    paths = {}
    for file in sorted(directory.rglob("*")):
        name = file.name.casefold()
        if name in expected and file.is_file():
            if name in paths:
                raise ValueError(f"Duplicate source filename in intake directory: {file.name}")
            paths[name] = file
    return paths


def intake(scene, index):
    area,day,product = (scene[k] for k in ("area","day","landsat_level1_scene"))
    basic = {"area":area,"day":day,"pan_record":{"LANDSAT_PRODUCT_ID":product}}
    filenames = [scene[k] for k in ("b8_expected_filename","mtl_expected_filename")]
    missing = [n for n in filenames if n.casefold() not in index]
    if missing:
        return basic | {"status":"missing","missing_filenames":missing,"error":"Exact official Band 8 and MTL required"}
    raster,mtl = (index[n.casefold()] for n in filenames)
    try:
        coefficients = official_metadata(mtl,scene)
        values, grid, origin, fraction = render_band(raster,coefficients,scene)
        destination = DEST/f"{area}_{day}_B8.tif"
        temporary = destination.with_suffix(".part.tif")
        exposed = write_raster(temporary,grid,values[np.newaxis],
                               ("Landsat Band 8 apparent reflectance scaled by 10000",),dtype="int16")
        temporary.replace(destination)
        exposed["path"] = destination.relative_to(ROOT).as_posix()
    except (ValueError, KeyError, OSError, rasterio.errors.RasterioError) as failure:
        return basic | {"status":"rejected","error":str(failure)}
    return basic | {"status":"ok","p_bands":exposed,
                    "original_files_sha256":{p.name:checksum(p) for p in (raster,mtl)},
                    "original_source_grid":origin,"positive_output_fraction":fraction,
                    "official_scaling_coefficients":coefficients}


def run(directory):
    fixed = json.loads(plan.OUT.read_bytes())
    for file,digest in fixed["script_and_protocol_sha256"].items():
        verify_source(ROOT/file,digest)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    scenes = [row for region in fixed["sites"].values() for row in region]
    names = {r[k].casefold() for r in scenes for k in ("b8_expected_filename","mtl_expected_filename")}
    index = source_inputs(directory,names)
    signature = checksum(plan.OUT)
    earlier = json.loads(OUTPUT.read_bytes()) if OUTPUT.is_file() else None
    if earlier and earlier["freeze_sha256"]!=signature:
        raise ValueError("The existing intake output belongs to a different preregistration")
    preserved = {(r["area"],r["day"]):r for r in earlier["dates"] if r["status"]=="ok"} if earlier else {}
    rows = []
    for scene in scenes:
        current = intake(scene,index)
        key = scene["area"],scene["day"]
        if current["status"]!="ok" and key in preserved:
            current = preserved[key]
            verify_source(ROOT/current["p_bands"]["path"],current["p_bands"]["sha256"])
        rows.append(current)
    received = {a:sum(r["area"]==a and r["status"]=="ok" for r in rows) for a in fixed["sites"]}
    write_json(OUTPUT,{"freeze_sha256":signature,"pan_source":"USGS Landsat Collection 2 Level-1",
                      "intake_program_sha256":checksum(Path(__file__)),
                      "real_pan_ready_by_area":received,"dates":rows})
    print(received,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=DEFAULT_INCOMING)
    run(parser.parse_args().directory)
