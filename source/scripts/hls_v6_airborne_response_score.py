"""Score the fixed independent HLS reference and decompose narrow-NIR sampling."""

import argparse
import csv
from pathlib import Path

from affine import Affine
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from scipy import sparse
import shapely

from hls_v5_bandpass import SHIFTS, ndvi
from hls_v5_products import checksum
import hls_v6_bioscape_hls_witness as witness
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import ROOT, write_json
from hls_v6_joint_sampling import conserved_sharpen
from hls_v6_pareto_case import asset, write_raster
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = witness.source.OUT
RESULT = OUT / "BIOSCAPE_INDEPENDENT_CROSS_PLATFORM_AND_SPATIAL_HEADROOM.json"
PIXELS = OUT / "BIOSCAPE_COMMON_30M_PIXELS.csv"
PHASES = (0., 5., 10., 15.)
COMPLETE = .999
METRICS = ("red", "nir", "ndvi", "nirv")


def index_values(red, nir):
    vi = ndvi(red, nir)
    return np.stack((red, nir, vi, vi*nir), axis=-1)


def numbers(error):
    return {"mae": float(np.mean(abs(error))), "bias": float(np.mean(error)),
            "rmse": float(np.sqrt(np.mean(error**2)))}


def measure(value, target, selection):
    if not selection.any():
        return {"n": 0}
    errors = value[selection] - target[selection]
    return {"n": int(selection.sum()), **{key: numbers(column) for key, column in zip(METRICS, errors.T, strict=True)}}


def overlap_matrix(src, dst):
    """Clip recipient pixel polygons to each measured 4 m square in its own UTM."""
    dims, source, input_crs = src
    shape, target, output_crs = dst
    y, x = np.indices((shape[0]+1, shape[1]+1))
    xx, yy = target * (x, y)
    tr = Transformer.from_crs(output_crs, input_crs, always_xy=True)
    sx, sy = (~source) * tr.transform(xx, yy)
    corners = np.stack((sx, sy), axis=-1)
    corners = np.stack((corners[:-1, :-1], corners[:-1, 1:], corners[1:, 1:], corners[1:, :-1]), axis=-2)
    rows, cols, weights = [], [], []
    for index, p in enumerate(corners.reshape(-1, 4, 2)):
        low = np.floor(p.min(axis=0)).astype(int)
        high = np.ceil(p.max(axis=0)).astype(int)
        if np.any(low < 0) or np.any(high > dims[::-1]):
            continue
        a, b = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
        polygon = shapely.Polygon(p)
        fraction = shapely.area(shapely.intersection(shapely.box(a, b, a+1, b+1), polygon)) / polygon.area
        touches = fraction > 1e-12
        if abs(fraction[touches].sum() - 1.) > 1e-8:
            raise AssertionError("Target pixel overlap fails full area conservation")
        rows.extend(np.full(int(touches.sum()), index))
        cols.extend((dims[1]*b + a)[touches])
        weights.extend(fraction[touches])
    return sparse.csr_matrix((weights, (rows, cols)), shape=(np.prod(shape), np.prod(dims)))


def integrate(matrix, value, target_shape):
    data = value.ravel()
    valid = np.isfinite(data)
    area = matrix @ valid.astype(float)
    total = matrix @ np.where(valid, data, 0.)
    return np.divide(total, area, out=np.full_like(total, np.nan), where=area >= COMPLETE).reshape(target_shape)


def load_airborne(record):
    path = ROOT / record["path"]
    verify_source(path, record["sha256"])
    with np.load(path, allow_pickle=False) as data:
        bands = data["bands"].astype(float)
        crs = CRS.from_wkt(data["crs_wkt"].item())
        return dict(zip(data["band_names"], np.moveaxis(bands, -1, 0), strict=True)), (bands.shape[:2], Affine(*data["transform"]), crs)


def hls_numbers(record):
    fields, template = {}, None
    for side, keys in witness.OPTICAL.items():
        for name in keys:
            values, grid = asset(record["layers"], side, name)
            if template is None:
                template = grid
            if grid[:2] != template[:2] or (grid[2] != template[2] and not
                    same_projected_mapping(grid[2].to_wkt(), template[2].to_wkt())):
                raise ValueError(f"HLS raster is not on the common 30 m grid for {record['identifier']} {side}/{name}")
            fields[side, name] = values if name == "Fmask" else values*.0001
    products = {a: index_values(fields[a, "B04"], fields[a, b]) for a, b in (("l", "B05"), ("s", "B8A"))}
    clear = np.logical_and.reduce([((v & 63) == 0) & (v >> 6 <= 2)
                                   for v in [np.nan_to_num(fields[a, "Fmask"], nan=255).astype(int) for a in ("l", "s")]])
    clear &= np.logical_and.reduce([((x[..., :2] > .005) & (x[..., :2] < 1.)).all(axis=-1) for x in products.values()])
    angles = {}
    for row in record["layers"]:
        if row["band"] in witness.ANGLE and row["status"] == "ok":
            values, _ = asset(record["layers"], row["side"], row["band"])
            values = values[np.isfinite(values)]
            if len(values):
                angles[f"{row['side']}_{row['band']}"] = float(np.median(values)*.01)
    return products, clear, template, angles


def area_at(native, grid, layout):
    shape, dest, _ = layout
    raw = remap(native, grid[1], grid[2], *layout, Resampling.average)
    fraction = remap(np.isfinite(native).astype(float), grid[1], grid[2], *layout, Resampling.average)
    y, x = np.indices(shape)
    xa, ya = (~grid[1]) * (dest * (x, y))
    xb, yb = (~grid[1]) * (dest * (x+1, y+1))
    full = (xa >= -1e-7) & (ya >= -1e-7) & (xb <= native.shape[1]+1e-7) & (yb <= native.shape[0]+1e-7)
    return np.where(full & (fraction >= COMPLETE), raw, np.nan)


def headroom(bands, grid, oli):
    tf, crs = grid[1:]
    side = int((min(grid[0])*tf.a)//20)
    start = Affine(20., 0., tf.c, 0., -20., tf.f)
    coarse = (side, side), start, crs
    fine = (2*side, 2*side), start * Affine.scale(.5), crs
    original_b8a = bands["Sentinel-2B:B8A"]
    narrow = area_at(original_b8a, grid, coarse)
    wide = area_at(bands["Sentinel-2B:B08"], grid, fine)
    oracle10 = area_at(original_b8a, grid, fine)
    conserved, check = conserved_sharpen(wide, fine, narrow, coarse)
    local = []
    for dy in PHASES:
        for dx in PHASES:
            step = 30.
            t = Affine(step, 0., tf.c+dx, 0., -step, tf.f-dy)
            n = int((side*20-max(dx, dy))//step)
            dest = (n, n), t, crs
            narrow30 = area_at(original_b8a, grid, dest)
            oli_field = area_at(bands[oli], grid, dest)
            red30 = area_at(bands[oli.replace("B5", "B4")], grid, dest)
            estimates = {"native20_area": area_at(narrow, coarse, dest),
                         "native20_bilinear": remap(narrow, coarse[1], coarse[2], *dest, Resampling.bilinear),
                         "conserved_b08_detail": area_at(conserved, fine, dest),
                         "measured_b8a_10m_detail": area_at(oracle10, fine, dest)}
            coefficient, offset = SHIFTS["Sentinel-2B"][1]
            valid = np.logical_and.reduce([np.isfinite(narrow30), np.isfinite(oli_field), np.isfinite(red30),
                                           *(np.isfinite(x) for x in estimates.values())])
            if not valid.any():
                raise AssertionError("A fixed support phase has no common measured sampling cells")
            vegetation = valid & (ndvi(red30, oli_field) >= .45) & (ndvi(red30, oli_field) <= .90)
            summary = {}
            for name, keep in (("all", valid), ("vegetation", vegetation)):
                result = {"n": int(keep.sum())}
                if keep.any():
                    result["spectral_only_hls_nir_adjustment"] = numbers((coefficient*narrow30+offset-oli_field)[keep])
                    result["estimates"] = {name: {"spatial_only_error": numbers((p-narrow30)[keep]),
                                                  "narrow_nir_vs_oli": numbers((coefficient*p+offset-oli_field)[keep])}
                                           for name, p in estimates.items()}
                summary[name] = result
            local.append({"dy": dy, "dx": dx, **summary})
    return {"grid": "Aligned 10/20 m nominal MSI sampling of measured airborne fields, 16 fixed 30 m grid phases in airborne UTM",
            "conservation": check, "phase_results": local}


def site(airborne, hls, output):
    bands, native = load_airborne(airborne)
    products, keep, grid, angles = hls_numbers(hls)
    operator = overlap_matrix(native, grid)
    red, nir = [integrate(operator, bands[f"Landsat-9:{key}"], grid[0]) for key in ("B4", "B5")]
    target = index_values(red, nir)
    eligible = keep & np.isfinite(target).all(axis=-1)
    vegetation = eligible & (target[..., 2] >= .45) & (target[..., 2] <= .90)
    pairs = {"l30_vs_airborne": (products["l"], target), "s30_vs_airborne": (products["s"], target),
             "s30_vs_l30": (products["s"], products["l"])}
    scores = {key: {"all": measure(*data, eligible), "vegetation": measure(*data, vegetation)} for key, data in pairs.items()}
    name = airborne["identifier"]
    names = ("airborne_oli2", "hls_l30", "hls_s30")
    values = [target, products["l"], products["s"]]
    stack = np.concatenate(values, axis=-1)
    names = [f"{name}_{metric}" for name in names for metric in METRICS]
    geotiff = write_raster(output / f"{name}_third_platform_30m_stack.tif", grid,
                          np.moveaxis(np.where(eligible[..., None], stack, -9999.), -1, 0), tuple(names), "float64")
    points = []
    for y, x in zip(*np.where(eligible), strict=True):
        easting, northing = grid[1] * (x+.5, y+.5)
        points.append({"site": name, "row": int(y), "column": int(x), "x": easting, "y": northing,
                       "vegetation": int(vegetation[y, x]), **dict(zip(names, stack[y, x], strict=True))})
    record = {"identifier": name, "covered_hls_cells": int(np.isfinite(target).all(axis=-1).sum()),
              "angle_medians_degrees": angles, "hls_crs": grid[2].to_string(), "source_crs": native[2].to_string(),
              "metrics": scores, "reflectance_and_index_raster": geotiff,
              "physical_nir_headroom": headroom(bands, native, "Landsat-9:B5")}
    return record, points


def run(freeze, airborne_file, hls_file, result, table):
    source = witness.read(airborne_file)
    products = witness.read(hls_file)
    verify_source(freeze, products["freeze_sha256"])
    verify_source(airborne_file, products["airborne_receipt_sha256"])
    native = {r["identifier"]: r for r in source["records"]}
    if set(native) != {r["identifier"] for r in products["records"]} or any(r["status"] != "optical_complete" for r in products["records"]):
        raise ValueError("All registered HLS optical windows are required")
    summaries, points = [], []
    for hls in products["records"]:
        row, pixels = site(native[hls["identifier"]], hls, OUT)
        print(row["identifier"], {k: {pop: row["metrics"][k][pop]["n"] for pop in ("all", "vegetation")}
                                  for k in row["metrics"]}, flush=True)
        summaries.append(row)
        points.extend(pixels)
    if not points:
        raise ValueError("No clear common observed pixels in either fixed case")
    with table.open("w", encoding="utf-8", newline="") as tab:
        row = csv.DictWriter(tab, fieldnames=tuple(points[0]))
        row.writeheader()
        row.writerows(points)
    write_json(result, {"scope": "spatial windows from one date; independent AVIRIS-NG L2A reflectance, directional differences remain",
                        "frozen_case_selection_sha256": checksum(freeze), "original_hls_receipt_sha256": checksum(hls_file),
                        "source_code_sha256": checksum(Path(__file__)), "pixel_output": witness.receipt(table), "sites": summaries})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vegetation", action="store_true")
    options = parser.parse_args()
    if options.vegetation:
        run(*witness.VEGETATION_FILES, OUT / "BIOSCAPE_VEGETATION_INDEPENDENT_RESULTS.json", OUT / "BIOSCAPE_VEGETATION_COMMON_30M_PIXELS.csv")
    else:
        run(witness.FREEZE, witness.AIRBORNE, witness.HLS, RESULT, PIXELS)
