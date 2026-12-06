"""Run a fixed observed Sentinel-to-WRS NIR support transfer against BioSCape."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from affine import Affine
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import Point, shape

from hls_v5_bandpass import SHIFTS
from hls_v5_products import checksum
from hls_v6_airborne_response_score import OUT, hls_numbers, index_values, integrate, load_airborne, measure, overlap_matrix
from hls_v6_atmosphere import normal_factor
from hls_v6_bioscape_hls_witness import AIRBORNE, FREEZE, HLS, RAW_PATCH, VEGETATION_FILES, read, receipt, DAY
from hls_v6_inputs import ROOT, write_json
from hls_v6_joint_sampling import conserved_sharpen
from hls_v6_landsat8_c1_external_inputs import EARTH_BANDS, earth_quantification, public_msi_item
from hls_v6_pareto_case import asset, write_raster
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


FILES = (FREEZE, AIRBORNE, HLS, *VEGETATION_FILES)
DATA = RAW_PATCH.parent / "native_transfer"
CATALOGUE = OUT / "BIOSCAPE_NATIVE_SENSOR_CATALOGUES.json"
LOCK = OUT / "BIOSCAPE_NATIVE_WRS_TRANSFER_PILOT_FREEZE.json"
MANIFEST = OUT / "BIOSCAPE_NATIVE_WRS_TRANSFER_RECEIPTS.json"
SCORES = OUT / "BIOSCAPE_NATIVE_WRS_TRANSFER_SCORES.json"
KEYS = {"B03":10, "B08":10, "B8A":20, "SCL":20}


def product_rows():
    return [row for f in (HLS, VEGETATION_FILES[2]) for row in read(f)["records"]]


def freeze():
    sources = read(CATALOGUE)["landsat"]
    grids = []
    for x in sources:
        verify_source(ROOT / x["record"]["path"], x["record"]["sha256"])
        grids.append(np.asarray(x["wrs_transform"]))
    shift = (grids[1]-grids[0])[[2,5]]/30
    if not np.array_equal(grids[0][[0,1,3,4]], [30,0,0,-30]) or not np.array_equal(grids[1][[0,1,3,4]], [30,0,0,-30]):
        raise ValueError("Unexpected original Landsat Level 2 pixel geometry")
    if not np.allclose(shift, np.around(shift), atol=1e-10) or len({x["wrs_epsg"] for x in sources}) != 1:
        raise ValueError("The two original Landsat contributors have different WRS pixel phases")
    if any(not any(shape(s["geometry"]).covers(Point(*row["center"])) for s in sources) for row in product_rows()):
        raise ValueError("The three fixed patches need coverage by the original WRS scene records")
    record = {"scope": "one-day held reference diagnostic, exact 10/20 m MSI COG observations and original Landsat 30 m phase, no PAN or L30 optical fitting",
              "hls_legacy_platform_sources": sources, "original_wrs_lattice_delta_pixels": shift.tolist(),
              "manifest_sha256": {str(p.relative_to(ROOT)): checksum(p) for p in FILES},
              "actual_sentinel_bands": KEYS, "fixed_s2_clear_scl": [4,5],
              "processing": ["Use the existing S30 red and NIR as the official baseline", "Project all native NIR branches onto the original WRS 30 m phase, then cubic to fixed HLS grid",
                             "Compare coarse 20 m bilinear, coarse 20 m area, and 10 m B08-detail area with exact 20 m conservation",
                             "Also compare the WRS fine-minus-coarse detail component alone, isolating the added 10 m information at fixed integration",
                             "Convert deltas with the fixed HLS spectral slope and HLS angle c-factor. Compare directional consistency with the actual airborne field, no coefficient fit."]}
    if LOCK.exists() and record != read(LOCK):
        raise ValueError("The native WRS trial record has changed")
    if not LOCK.exists():
        write_json(LOCK, record)
    return record


def original_crop(name, layer, product, center):
    where = DATA / f"{name}_{layer}_native.tif"
    uri = product["assets"][EARTH_BANDS[layer]]["href"]
    if not where.exists():
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="20", GDAL_HTTP_MAX_RETRY="1"):
            with rasterio.open(uri) as original:
                resolution = KEYS[layer]
                if original.res != (float(resolution), float(resolution)) or original.nodata != 0.:
                    raise ValueError("The original Sentinel asset does not have the expected native support")
                x, y = rasterio.warp.transform("EPSG:4326", original.crs, [center[0]],[center[1]])
                row, col = original.index(x[0],y[0])
                half = 740//resolution
                ix = Window(col-half, row-half, 2*half, 2*half).intersection(Window(0,0,original.width,original.height))
                raw = original.read(1, window=ix)
                profile = {"driver": "GTiff", "count": 1, "height": raw.shape[0], "width": raw.shape[1],
                           "crs": original.crs, "transform": original.window_transform(ix), "dtype": raw.dtype,
                           "nodata": original.nodata, "compress": "deflate"}
                pending = where.with_suffix(".part.tif")
                with rasterio.open(pending, "w", **profile) as store:
                    store.write(raw, 1)
                pending.replace(where)
    return receipt(where) | {"source": uri, "status":"ok", "side":"s", "band":layer}


def acquire():
    freeze()
    DATA.mkdir(exist_ok=True)
    rows = []
    for case in product_rows():
        name, center = case["identifier"], case["center"]
        stac = DATA / f"{name}_original_sentinel_stac.json"
        official = read(ROOT / case["stac"]["s"]["path"])
        row = {"day": DAY, "area": name, "sentinel": official["id"], "sentinel_platform": official["properties"]["platform"]}
        if not stac.exists():
            item = public_msi_item(row, center, official)
            if item is None:
                raise ValueError(f"No verified original Sentinel-2 input window for {name}")
            write_json(stac, item)
        else:
            item = read(stac)
        with ThreadPoolExecutor(max_workers=4) as pool:
            layers = list(pool.map(lambda k: original_crop(name,k,item,center), KEYS))
        rows.append({"identifier": name, "stac": receipt(stac), "layers": layers, "quantification": earth_quantification(item)})
        write_json(MANIFEST, {"freeze_sha256": checksum(LOCK), "records": rows})
        print(name, item["id"], {k["band"]:k["bytes"] for k in layers}, flush=True)


def original_nir(record):
    raw = {k: asset(record["layers"], "s", k) for k in KEYS}
    scl, cls = raw["SCL"]
    valid = np.isin(scl, [4,5]).astype(float)
    result = {}
    for k in ("B03", "B08", "B8A"):
        image, grid = raw[k]
        wanted = valid if grid == cls else remap(valid, *cls[1:], *grid, Resampling.nearest)
        q = record["quantification"]
        result[k] = np.where((wanted == 1.) & (image > 0.), (image+q["offsets"][k])/q["reflectance"], np.nan), grid
    return result


def wrs_context(output, source):
    shape, target, target_crs = output
    crs = CRS.from_epsg(source["wrs_epsg"])
    wrs = Affine(*source["wrs_transform"])
    w, s, e, n = transform_bounds(target_crs, crs, *rasterio.transform.array_bounds(*shape,target))
    win = from_bounds(w-120., s-120., e+120., n+120., transform=wrs)
    left, top = int(np.floor(win.col_off)), int(np.floor(win.row_off))
    right, bottom = int(np.ceil(win.col_off+win.width)), int(np.ceil(win.row_off+win.height))
    return (bottom-top, right-left), wrs*Affine.translation(left,top), crs


def complete_native_detail(wide, wide_grid, narrow, narrow_grid):
    detail, _ = conserved_sharpen(wide, wide_grid, narrow, narrow_grid)
    y, x = np.indices(narrow.shape)
    fx, fy = (~wide_grid[1]) * (narrow_grid[1] * (x, y))
    inside = (fx >= 0.) & (fy >= 0.) & (fx+2. <= wide.shape[1]) & (fy+2. <= wide.shape[0])
    fraction = remap(np.isfinite(detail).astype(float), *wide_grid[1:], *narrow_grid, Resampling.average)
    full = inside & (fraction >= 1.-1e-10) & np.isfinite(narrow)
    issued = remap(full.astype(float), *narrow_grid[1:], *wide_grid, Resampling.nearest) == 1.
    retained = np.where(issued, detail, np.nan)
    recombined = remap(retained, *wide_grid[1:], *narrow_grid, Resampling.average)
    error = float(np.max(abs(recombined[full]-narrow[full])))
    if int(issued.sum()) != 4*int(full.sum()) or error > 1e-7:
        raise AssertionError("Each emitted 20 m support cell must retain exactly four 10 m areas and its original mean")
    return retained, {"complete_native_20m_support_cells": int(full.sum()), "issued_10m_cells": int(issued.sum()),
                      "max_20m_recombination_error": error}


def score_site(record, observed, native, wrs):
    base, keeps, destination, angles = hls_numbers(record)
    air, air_grid = load_airborne(observed)
    source = original_nir(native)
    wide, wide_grid = source["B08"]
    narrow, narrow_grid = source["B8A"]
    detail, conserved = complete_native_detail(wide, wide_grid, narrow, narrow_grid)
    flight = overlap_matrix(air_grid, destination)
    truth = index_values(*(integrate(flight, air[f"Landsat-9:{k}"], destination[0]) for k in ("B4","B5")))
    l30 = base["l"]
    s30 = base["s"]
    trial = wrs_context(destination, wrs)
    coarse_native = integrate(overlap_matrix(narrow_grid, destination), narrow, destination[0])
    green, green_grid = source["B03"]
    native_green = integrate(overlap_matrix(green_grid,destination),green,destination[0])
    hls_green, _ = asset(record["layers"], "s", "B03")
    valid_green = keeps & np.isfinite(hls_green+native_green)
    green_delta = hls_green[valid_green]*.0001-native_green[valid_green]
    inverse = -.1 if native["quantification"]["offsets"]["B03"] == 0. else .1
    green_offset_audit = [float(np.mean(abs(green_delta-shift))) for shift in (0.,inverse)]
    if valid_green.sum() < 500 or green_offset_audit[0] >= green_offset_audit[1]:
        raise ValueError("The genuine MSI COG reflectance encoding failed the non-target green control")

    later = {"wrs_bilinear_20m": remap(narrow,*narrow_grid[1:],*trial,Resampling.bilinear),
             "wrs_area_20m": integrate(overlap_matrix(narrow_grid,trial),narrow,trial[0]),
             "wrs_area_conserved_10m": integrate(overlap_matrix(wide_grid,trial),detail,trial[0])}
    aligned = {k: remap(v,*trial[1:],*destination,Resampling.cubic) for k,v in later.items()}
    angle = {(a,b): asset(record["layers"],a,b)[0]*.01 for a,b in (("s","SZA"),("l","SZA"),("s","SAA"),("s","VAA"),("s","VZA"))}
    factor = SHIFTS["Sentinel-2B"][1][0]*normal_factor(angle,"B8A")
    red, base_nir = s30[...,0], s30[...,1]
    fields = {"hls_s30":s30, **{k:index_values(red,base_nir+factor*(v-coarse_native)) for k,v in aligned.items()},
              "s30_add_only_observed_10m_detail":index_values(red,base_nir+factor*(aligned["wrs_area_conserved_10m"]-aligned["wrs_area_20m"]))}
    valid = keeps & np.isfinite(truth).all(axis=-1) & np.isfinite(coarse_native)
    valid &= np.logical_and.reduce([np.isfinite(v).all(axis=-1) for v in fields.values()])
    veg = valid & (truth[...,2]>=.45) & (truth[...,2]<=.90)
    if not valid.any():
        raise ValueError("No common clear real-airborne pixels survived the fixed native WRS transfer")
    result = {k:{"airborne_all":measure(v,truth,valid), "airborne_vegetation":measure(v,truth,veg),
                 "hls_l30_vegetation":measure(v,l30,veg), "hls_l30_all":measure(v,l30,valid)} for k,v in fields.items()}
    name = record["identifier"]
    raster = write_raster(OUT / f"{name}_native_wrs_pilot_nir.tif", destination,
                          np.stack([np.where(valid,v[...,1],-9999.) for v in (truth,l30,*fields.values())]),
                          ("Airborne directional OLI2", "HLS L30", *fields), "float64")
    return {"identifier":name,"scores":result,"green_offset_audit":green_offset_audit, "n_green_audit":int(valid_green.sum()),
            "native_20m_conservation":conserved,"saved_nir_raster":raster,"wrs_grid_affine":list(trial[1])[:6],"hls_angles_degrees":angles}


def score():
    lock, receipt_file = read(LOCK), read(MANIFEST)
    verify_source(LOCK, receipt_file["freeze_sha256"])
    for path, digest in lock["manifest_sha256"].items():
        verify_source(ROOT/path.replace("\\", "/"),digest)
    original = {r["identifier"]:r for f in (AIRBORNE,VEGETATION_FILES[1]) for r in read(f)["records"]}
    native = {r["identifier"]:r for r in receipt_file["records"]}
    result = [score_site(x,original[x["identifier"]],native[x["identifier"]],lock["hls_legacy_platform_sources"][0]) for x in product_rows()]
    write_json(SCORES,{"native_wrs_freeze_sha256":checksum(LOCK),"native_input_receipt_sha256":checksum(MANIFEST),
                      "script_sha256":checksum(Path(__file__)),"records":result})
    for row in result:
        print(row["identifier"],{k:tuple(v[p]["n"] for p in ("airborne_all","airborne_vegetation")) for k,v in row["scores"].items()},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("acquire","score"))
    stages = {"acquire":acquire,"score":score}
    stages[cli.parse_args().stage]()
