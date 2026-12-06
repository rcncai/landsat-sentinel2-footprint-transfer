"""Add fixed measurements to the unchanged V6 conserved-support estimator."""

from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage

from hls_v5_bandpass import ndvi
from hls_v5_products import checksum
import hls_v6_joint_band_diagnostic as band_ratio
import hls_v6_joint_sampling as native
import hls_v6_pan_sparse_transfer as physical
from hls_v6_inputs import ROOT
from hls_v6_pan_registration_probe import hp
from hls_v6_sparse_support import area_stats
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


NIRV_STATISTIC = "nirv_mae"


def metrics(predicted, truth):
    estimate = np.clip(predicted, .00005, 1.)
    nirv = ndvi(*estimate.T)*estimate[:, 1]
    observed = ndvi(*truth.T)*truth[:, 1]
    return area_stats(predicted, truth) | {NIRV_STATISTIC: float(np.mean(abs(nirv-observed)))}


def asset(rows, side, band):
    info = next(r for r in rows if r["side"] == side and r["band"] == band)
    if info["status"] != "ok":
        raise ValueError(f"Unavailable HLS layer {side}/{band}")
    source = ROOT / info["path"]
    verify_source(source, info["sha256"])
    with rasterio.open(source) as file:
        grid = file.shape, file.transform, file.crs
        data = file.read(1).astype(float)
        data[data == file.nodata] = np.nan
    return data, grid


def footprint_audit(row, output):
    metadata = row["alternate"]["metadata"]
    verify_source(ROOT / metadata, row["alternate"]["xml_sha256"])
    raw = {band: item | {"radiometric_metadata": metadata} for band, item in row["raw_native_assets"].items()}
    wide, wide_grid = native.read(raw, row["wrs"]["quantization"], "B08")
    nir, nir_grid = native.read(raw, row["wrs"]["quantization"], "B8A")
    present, _ = native.conserved_sharpen(wide, wide_grid, nir, nir_grid)
    nrows, ncols = np.indices(nir.shape)
    xmin, ymax = nir_grid[1] * (ncols, nrows)
    wide_x, wide_y = ~wide_grid[1] * (xmin, ymax)
    full = (wide_x >= 0) & (wide_y >= 0) & (wide_x+2 <= wide.shape[1]) & (wide_y+2 <= wide.shape[0])
    available = remap(np.isfinite(present).astype(float), wide_grid[1], wide_grid[2], *nir_grid, Resampling.average)
    full &= (available >= 1.-1e-10) & np.isfinite(nir) & (nir>.03)
    if not full.any():
        raise ValueError("No complete 20 m measured support for the emitted native product")
    good = remap(full.astype(float), nir_grid[1], nir_grid[2], *wide_grid, Resampling.nearest) == 1.
    issued = np.where(good, present, np.nan)
    mean = remap(issued, wide_grid[1], wide_grid[2], *nir_grid, Resampling.average)
    delta = float(np.max(abs(mean[full]-nir[full])))
    if delta > 1e-7 or np.count_nonzero(good) != 4*np.count_nonzero(full):
        raise AssertionError("All emitted 20 m footprints must retain four 10 m areas and the exact measured mean")

    wide20 = remap(wide, wide_grid[1], wide_grid[2], *nir_grid, Resampling.average)
    b08_differences, b8a_differences = [], []
    for axis in (0, 1):
        base = np.moveaxis(full, axis, 0)
        adjacent = base[:-1] & base[1:]
        b08_differences.extend(np.moveaxis(np.diff(wide20, axis=axis), axis, 0)[adjacent])
        b8a_differences.extend(np.moveaxis(np.diff(nir, axis=axis), axis, 0)[adjacent])
    a, b = np.asarray(b08_differences), np.asarray(b8a_differences)
    diagonal_support = len(b)
    correlation = float(np.corrcoef(a, b)[0, 1]) if len(b) > 3 and min(np.std(a), np.std(b)) > 0 else None
    result = {"complete_20m_footprints": int(full.sum()), "actual_10m_subpixels": int(good.sum()),
              "max_20m_recombined_mean_error": delta, "valid_20m_neighbor_pairs": diagonal_support,
              "b08_b8a_adjacent_difference_correlation": correlation,
              "median_abs_20m_b8a_difference": float(np.median(abs(b))) if len(b) else None}
    if output is not None:
        wide_layer = np.where(np.isfinite(issued), issued, -9999.)
        result["native_conserved_product"] = write_raster(output, wide_grid, wide_layer[np.newaxis],
                                                           ("B8A conserved 20 m support on 10 m footprints",), dtype="float64")
    return result


def independent_features(row, directions):
    l, gl = asset(row["layers"], "l", "B06")
    s, gs = asset(row["layers"], "s", "B11")
    fl, _ = asset(row["layers"], "l", "Fmask")
    fs, _ = asset(row["layers"], "s", "Fmask")
    if gl != gs or gl[1].a != 30:
        raise ValueError("SWIR geometric check needs a common 30 m frame")
    clear = np.isfinite(fl) & np.isfinite(fs)
    clear &= ((np.nan_to_num(fl, nan=255).astype(int) & 63) == 0) & ((np.nan_to_num(fs, nan=255).astype(int) & 63) == 0)
    clear &= np.isfinite(l) & np.isfinite(s) & (l>0) & (s>0)
    expected, observed = (hp(np.where(clear, item*.0001, np.nan)) for item in (l, s))
    grad = np.asarray(np.gradient(expected))
    energy = np.linalg.norm(grad, axis=0)
    rows = np.indices(l.shape)[0]
    answer = []
    for half, measured in enumerate(directions):
        d = np.asarray(measured["measurement_shift_row_col_metres"])/30
        registered = [ndimage.shift(observed, amount, order=1, mode="constant", cval=np.nan, prefilter=False)
                      for amount in ((0, 0), d, -d)]
        gradients = [np.asarray(np.gradient(image)) for image in registered]
        lot = ((rows >= l.shape[0]//2) == bool(half)) & np.isfinite(energy)
        valid = lot & np.logical_and.reduce([np.isfinite(v).all(axis=0) for v in gradients])
        if valid.sum() < 120:
            continue
        limit = float(np.quantile(energy[valid], .75))
        edges = valid & (energy > limit) & (energy > 0)
        if edges.sum() < 30:
            continue
        destination = grad[:, edges].ravel()
        similarities = [float(np.corrcoef(destination, vector[:, edges].ravel())[0, 1]) for vector in gradients]
        if np.isfinite(similarities).all():
            answer.append({"half": half, "n_swir_edge_pixels": int(edges.sum()),
                           "zero_measured_reverse_gradient_correlation": similarities})
    return answer


def write_raster(path, grid, layers, names, dtype="float32"):
    shape, transform, crs = grid
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=shape[1], height=shape[0], count=len(layers), dtype=dtype,
                       crs=crs, transform=transform, nodata=-9999., compress="deflate") as output:
        output.write(layers.astype(dtype))
        output.descriptions = names
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": checksum(path)}


def nirv_product(row, formed, output):
    target = ROOT / formed["path"]
    verify_source(target, formed["sha256"])
    with rasterio.open(target) as source:
        data = source.read([1,2,3,4,5,7,9]).astype(float)
        grid = source.shape, source.transform, source.crs
    l30_nir, _ = asset(row["layers"], "l", "B05")
    issued = data[4] == 1
    rated = issued & (data[2] != -9999.)
    fields = (np.where(issued, data[0]*data[5], -9999.), np.where(issued, data[1]*data[6], -9999.),
              np.where(rated, data[2]*l30_nir*.0001, -9999.))
    return write_raster(output, grid, np.asarray(fields), ("Original HLS S30 NIRv", "Corrected S30 NIRv", "Held out HLS L30 NIRv"))


def verify_nirv_map(record):
    key = record["nirv_product"]
    path = ROOT / key["path"]
    verify_source(path, key["sha256"])
    with rasterio.open(path) as source:
        if source.count != 3 or source.res != (30., 30.):
            raise ValueError("Unexpected NIRv output dimensions")
        layers = source.read().astype(float)
    rr, cc = np.indices(layers[0].shape)
    quadrant = 2*(rr >= rr.shape[0]//2)+(cc >= cc.shape[1]//2)
    compared = 0
    for r in record["overlap_folds"]:
        valid = (layers[2] != -9999.) & (quadrant == r["quadrant"])
        if valid.sum() != r["n"]:
            raise AssertionError("NIRv maps must reproduce the fixed receiver support")
        for i, method in ((0, "official"), (1, physical.PROPOSED)):
            computed = float(np.mean(abs(layers[i, valid]-layers[2, valid])))
            expected = r["limited_donor_scores"]["32"][method][NIRV_STATISTIC]
            np.testing.assert_allclose(computed, expected, rtol=0., atol=1e-7)
        compared += int(valid.sum())
    return compared


def evaluate(row, directions, spectral, product_dir=None):
    with patch.object(physical, "area_stats", metrics):
        proof = physical.assess(row, directions, spectral, guarded=True, product_dir=product_dir, main_method=physical.PROPOSED)
        scored = [{"quadrant": f["quadrant"], "n": f["n"], "donors": f["donor_count"],
                   "limited_donor_scores": {"32": f["metrics"]}} for f in proof["folds"]]
        opened = {"area": row["area"], "site": row["area"], "day": row["day"], "overlap_folds": scored}
        control = band_ratio.compare_scene(row, opened, directions, spectral)
    stem = f"{row['area']}_{row['day']}"
    record = {"overlap_folds": control["overlap_folds"], "independent_swir_geometry": independent_features(row, directions)}
    if scored:
        conservation_path = product_dir / f"{stem}_conserved_native_b8a.tif" if product_dir is not None else None
        record["conserved_support"] = footprint_audit(row, conservation_path)
    if "application_product" in proof:
        record["application_product"] = proof["application_product"]
        record["nirv_product"] = nirv_product(row, proof["application_product"], product_dir / f"{stem}_nirv.tif")
    return record
