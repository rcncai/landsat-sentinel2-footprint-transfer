"""Prepare only pre-score geometry, public DEM and original scene receipts for relief validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from hls_v5_products import checksum, credentials
from hls_v6_bioscape_hls_witness import read, receipt
from hls_v6_bioscape_terrain_transfer import DEM_BASE, relief, tile_name
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
import hls_v6_landsat8_c1_external_inputs as optical
import hls_v6_landsat8_c1_aligned_pan as aligned
import hls_v6_landsat8_c1_frozen_sources as old_cohort
import hls_v6_landsat8_c1_prospective_geometry as old_geometry
from hls_v6_pareto_case import asset
import hls_v6_prospective_switch_intervals as interval
import hls_v6_relief_prospective_screen as fixed
from hls_v6_relief_source_second_window import OUT as RECOVERED
from hls_v6_relief_wide_visible_recovery import QUALIFIED
from scientific_replay import verify_source


BASE = RESULTS/"relief_independent"
DATA = R6/"relief_independent"
SOURCE = BASE/"BLIND_NATIVE_SOURCE_COHORT.json"
TIES_SOURCE = BASE/"READY_BLUE_GREEN_SOURCE.json"
PRE_SUN = BASE/"BLIND_SOLAR_AND_MASK_RECEIPTS.json"
TERRAIN = BASE/"PUBLIC_DEM_RECEIPTS.json"
PAN = BASE/"BLIND_ALIGNED_PAN.json"
NATIVE = BASE/"BLIND_NATIVE_MSI_CATALOGUE.json"
MSI_READY = BASE/"BLIND_VERIFIED_MSI.json"
SWITCH = BASE/"BLIND_REAL_SWITCH_INTERVALS.json"
PLAN = BASE/"PROSPECTIVE_RELIEF_PRODUCT_FREEZE.json"
OPTICAL = BASE/"FIRST_HLS_SCORING_INPUTS.json"
GEOMETRY = BASE/"TARGET_INDEPENDENT_PAN_GEOMETRY.json"
ENDPOINTS = BASE/"REAL_SWITCH_REFERENCE_INPUTS.json"
NUMERICAL = BASE/"FIRST_NUMERICAL_SCORING_LOCK.json"
OLD_PLAN = optical.PLAN


def hls_catalogues():
    record = read(fixed.INVENTORY)
    catalogue = {}
    for key,value in record["hls_stac_records_sha256"].items():
        verify_source(ROOT/key,value)
        catalogue.update({row["id"]:row for row in read(ROOT/key)["records"]})
    return catalogue,record["hls_stac_records_sha256"]


@contextmanager
def paths():
    with patch.multiple(optical,BASE=BASE,DATA=DATA,MSI=NATIVE,MSI_RECOVERED=MSI_READY,PLAN=PLAN,INPUTS=OPTICAL,
                        SWITCH_INPUTS=ENDPOINTS,SCORE_LOCK=NUMERICAL,hls_catalogues=hls_catalogues), \
            patch.multiple(aligned,DATA=DATA/"c1_pan",OUT=PAN), patch.multiple(old_cohort,PLAN=SOURCE,TIES=SWITCH), \
            patch.object(optical.native_ties,"OUT",TIES_SOURCE), patch.object(optical.quality,"OUT",PRE_SUN), \
            patch.multiple(old_geometry,DATA=DATA/"evaluation_grid_pan",OUT=GEOMETRY):
        yield


def checked_source_rows():
    details = read(RECOVERED)
    verify_source(fixed.OUT,details["ancillary_sha256"])
    exact = optical.by_date(details["records"])
    ready = {k:r for k,r in exact.items() if r["status"]==QUALIFIED}
    solar = optical.by_date(read(fixed.OUT)["records"])
    chosen = [solar[k] for k in sorted(ready)]
    for row in chosen:
        target = ready[row["area"],row["day"]]
        for evidence in (*old_cohort.source_receipts(target),*row["layers"]):
            verify_source(ROOT/evidence["path"],evidence["sha256"])
    return chosen,ready


def store_once(path, record):
    if path.exists():
        if record!=read(path):
            raise ValueError(f"Already recorded blinded source input changed in {path.name}")
    else:
        write_json(path,record)


def capture_sun(row, book, auth, centers):
    name,day = row["area"],row["day"]
    folder = DATA/"pre_target_solar_angles"
    original = {(x["side"],x["band"]):x for x in row["layers"]}
    items = []
    for side,product in (("l","landsat"),("s","sentinel")):
        mask = original[side,"Fmask"]
        import shutil
        local = folder/Path(mask["path"]).name
        if not local.is_file():
            shutil.copyfile(ROOT/mask["path"],local)
        verify_source(local,mask["sha256"])
        value = fixed.archived.earlier.masked_grid_crop(name,day,side,"SAA",book[row[product]],auth,
                   destination=folder,center=centers[name],path_root=ROOT)
        if value["status"]!="ok":
            raise OSError(f"The original solar azimuth is unavailable in {name} {day}")
        items.append(value)
    return row | {"layers":[*row["layers"],*items]}


def dem(area, center, representative):
    grid = asset(representative["layers"],"l","Fmask")[1]
    tile = tile_name(*center)
    uri = f"{DEM_BASE}{tile}/{tile}.tif"
    target = DATA/"terrain"/f"{area}_glo30.tif"
    if not target.is_file():
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="20",GDAL_HTTP_MAX_RETRY="1"):
            with rasterio.open(uri) as remote:
                bbox = transform_bounds(grid[2],remote.crs,*array_bounds(*grid[0],grid[1]))
                w = from_bounds(*bbox,transform=remote.transform)
                left,top = np.floor([w.col_off,w.row_off]).astype(int)-20
                right,bottom = np.ceil([w.col_off+w.width,w.row_off+w.height]).astype(int)+20
                used = Window(left,top,right-left,bottom-top).intersection(Window(0,0,remote.width,remote.height))
                data = remote.read(1,window=used)
                kwargs = {"driver":"GTiff","width":data.shape[1],"height":data.shape[0],"count":1,"dtype":data.dtype,
                          "crs":remote.crs,"transform":remote.window_transform(used),"nodata":remote.nodata,"compress":"deflate"}
                with rasterio.open(target,"w",**kwargs) as save:
                    save.write(data,1)
    r = {"area":area,"uri":uri,**receipt(target)}
    slope,_ = relief(r,grid)
    r["actual_share_at_least_20_degrees"] = float((slope>=20.).mean())
    r["valid_dem_share"] = float(np.isfinite(slope).mean())
    if r["valid_dem_share"]<.99:
        raise ValueError(f"Incomplete terrain coverage inside registered geography {area}")
    return r


def prepare():
    if PLAN.exists() or OPTICAL.exists():
        raise FileExistsError("The blinded source stage must precede exposure of evaluation data")
    for p in (BASE,DATA/"terrain",DATA/"c1_pan",DATA/"pre_target_solar_angles"):
        p.mkdir(parents=True,exist_ok=True)
    centers = read(fixed.LOCK)["new_regions"]
    original,exact = checked_source_rows()
    book, metadata = hls_catalogues()
    auth = credentials([(x["day"],0,book[x["landsat"]],book[x["sentinel"]]) for x in original])
    if PRE_SUN.exists():
        anchor = read(PRE_SUN)
        verify_source(RECOVERED,anchor["native_receipt_sha256"])
        observed = anchor["records"]
    else:
        with ThreadPoolExecutor(max_workers=6) as pool:
            observed = list(pool.map(lambda row:capture_sun(row,book,auth,centers),original))
        write_json(PRE_SUN,{"native_receipt_sha256":checksum(RECOVERED),"target_red_nir_values_ever_opened_here":0,"records":observed})
    dem_records = [dem(k,c,next(a for a in observed if a["area"]==k)) for k,c in centers.items()]
    store_once(TERRAIN,{"scope":"GLO-30 heights only at fixed new regions", "sources":dem_records})
    dates = [exact[row["area"],row["day"]] for row in observed]
    store_once(TIES_SOURCE,{"source_sha256":checksum(RECOVERED),"dates":dates})
    sites = {k:[] for k in centers}
    for row in observed:
        exact_record = exact[row["area"],row["day"]]
        keys = ("area","day","landsat","sentinel","landsat_platform","sentinel_platform","nominated_gap_minutes")
        sites[row["area"]].append({k:row[k] for k in keys} | {"original_hls_local_c2_scene":exact_record["level1_id_in_hls_source_header"],
                                                            "center_lon_lat":centers[row["area"]]})
    p = {"scope":"Independent blind intake at two mountain regions. The HLS receiver footprint is fixed.","centers":centers,
         "sites":sites,"pan_receiver_side_pixels":160,"target_red_nir_pixels_evaluated":0,
         "source_hashes":metadata | {f.relative_to(ROOT).as_posix():checksum(f) for f in (RECOVERED,PRE_SUN,TIES_SOURCE,TERRAIN)}}
    store_once(SOURCE,p)
    with paths():
        if not PAN.is_file():
            with ThreadPoolExecutor(max_workers=4) as pool:
                pan = list(pool.map(aligned.prepare,dates))
            write_json(PAN,{"source_plan_sha256":checksum(SOURCE),"source_alignment_sha256":checksum(TIES_SOURCE),
                            "target_reflectance_pixels_opened":0,"dates":pan})
        if not NATIVE.is_file():
            optical.catalogue()
        if not MSI_READY.is_file():
            optical.recover_catalogue()
    print({a:len(r) for a,r in sites.items()}, {x["area"]:x["actual_share_at_least_20_degrees"] for x in dem_records},flush=True)


def temporal():
    plan = read(SOURCE)
    for name,digest in plan["source_hashes"].items():
        verify_source(ROOT/name,digest)
        p = ROOT/name
        pattern = "stac_pan_l8_c1_"
        if p.name.startswith(pattern):
            alias = p.with_name(p.name.replace(pattern,"stac_band_blend_",1))
            if not alias.exists():
                alias.write_bytes(p.read_bytes())
            verify_source(alias,digest)
    with patch.multiple(interval,PLAN=SOURCE,ANCHORS=PRE_SUN,OUT=SWITCH,DATA=DATA/"switch_masks",crop=fixed.archived.earlier.masked_grid_crop):
        interval.run("replay" if SWITCH.exists() else "register")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","temporal"))
    {"prepare":prepare,"temporal":temporal}[cli.parse_args().action]()
