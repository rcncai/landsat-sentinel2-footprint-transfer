"""Measure registration from the prospective historical C1 PAN, without L30 optical targets."""

from pathlib import Path

from affine import Affine
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling

import hls_v6_landsat8_c1_external_inputs as inputs
import hls_v6_sedoo_pan_geometry as old_geometry
from hls_v5_products import checksum
from hls_v6_external_geometry_recovery import save_like
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset, write_raster
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = inputs.BASE / "INDEPENDENT_PAN_GEOMETRY.json"
DATA = inputs.DATA / "evaluation_grid_pan"


def original_green_frame(case, band, hls_grid):
    receipt = case["raw_native_assets"][band]
    source = ROOT / receipt["path"]
    verify_source(source, receipt["sha256"])
    crs = hls_grid[2]
    with rasterio.open(source) as f:
        if f.crs == crs:
            return receipt
        transform = Transformer.from_crs(f.crs, crs, always_xy=True)
        corners = np.column_stack(f.transform * (np.array([0., f.width, f.width, 0.]), np.array([0., 0., f.height, f.height])))
        transformed = np.column_stack(transform.transform(*corners.T))
        changes = transformed - corners
        if not np.isfinite(changes).all() or not np.allclose(changes, changes[0], atol=1e-5, rtol=0.):
            raise ValueError("The MSI geometry and official HLS coordinates are not a pure encoding change")
        dx, dy = changes[0]
        native = Affine.translation(float(dx), float(dy)) * f.transform
        same_pixels = f.read(1)
        profile = f.profile | {"crs": crs, "transform": native}
    output = DATA / f"{case['area']}_{case['day']}_{band}_verified_native_coordinates.tif"
    save_like(output, same_pixels, profile)
    with rasterio.open(output) as f:
        np.testing.assert_array_equal(f.read(1), same_pixels)
    return receipt | {"path": output.relative_to(ROOT).as_posix(), "sha256": checksum(output),
                      "original_image_sha256": receipt["sha256"], "only_crs_false_origin_translated": [float(dx), float(dy)]}


def pan_on_hls_grid(case, source, lattice):
    band, qa = source["p_bands"], source["p_mask"]
    for receipt in (band, qa):
        verify_source(ROOT / receipt["path"], receipt["sha256"])
    with rasterio.open(ROOT / band["path"]) as raw, rasterio.open(ROOT / qa["path"]) as flags:
        grid = raw.shape, raw.transform, raw.crs
        if grid != (flags.shape, flags.transform, flags.crs):
            raise ValueError("The archived C1 PAN and C2 support mask are on different grids")
        numeric = raw.read(1, masked=True).astype(float).filled(np.nan)
        measured = np.where(flags.read(1) == 0, numeric, np.nan)
    shape, transform, crs = lattice
    fine = (2 * shape[0], 2 * shape[1]), transform * Affine.scale(.5, .5), crs
    if (fine[1].a, fine[1].e) != (15., -15.):
        raise ValueError("Expected official 30 m and derived 15 m MGRS geometry")
    reflectance = remap(measured, *grid[1:], *fine, Resampling.bilinear)
    l30_qa, frame = asset(case["layers"], "l", "Fmask")
    native_clear = np.isfinite(l30_qa) & ((np.nan_to_num(l30_qa, nan=255.).astype(np.uint16) & 63) == 0)
    finest = remap(native_clear.astype(float), *frame[1:], *fine, Resampling.nearest)
    valid = np.isfinite(reflectance) & (reflectance > 0.) & (finest == 1.)
    key = f"{case['area']}_{case['day']}"
    emitted = write_raster(DATA / f"{key}_observed_pan_hls15.tif", fine, np.where(valid, reflectance, -9999.)[None],
                            ("C1 PAN reflectance x10000 on HLS grid, measured offset from exact C2",))
    mask = write_raster(DATA / f"{key}_quality_mask.tif", fine, (~valid).astype(np.int16)[None],
                       ("Original C2 and HLS clear support, 0 valid",), dtype="int16")
    return {"p_bands": emitted, "p_mask": mask}


def estimate(case, pan, eligibility):
    lattice = asset(case["layers"], "s", "B04")[1]
    actual = pan_on_hls_grid(case, pan, lattice)
    green, red = (original_green_frame(case, band, lattice) for band in ("B03", "B04"))
    adapted = case | {"raw_native_assets": case["raw_native_assets"] | {"B04": red}}
    raw_15 = old_geometry.optical.execution.route.original_displacement(adapted, green, actual)
    physical = old_geometry.physical
    other = physical.measured_offsets(adapted, actual, green, case["native_oli"])
    shortwave = old_geometry.swir.raster_inputs(case)
    shortwave1 = old_geometry.independent.displacement(shortwave[old_geometry.swir.SWIR1], lattice, other[physical.MULTI])
    mixed = [{old_geometry.SHIFT: np.mean([x[old_geometry.SHIFT], y[old_geometry.SHIFT]], axis=0).tolist()}
             for x, y in zip(other[physical.MULTI], shortwave1, strict=True)]
    shifts = {old_geometry.PAN: raw_15, old_geometry.VISIBLE: other[physical.MULTI], old_geometry.SWIR: shortwave1,
              old_geometry.MEAN: mixed, physical.PAN: other[physical.PAN], physical.DEGRADED: other[physical.DEGRADED],
              physical.ZERO: other[physical.ZERO]}
    metric = old_geometry.independent.independent_swir2(shortwave[old_geometry.swir.SWIR2], shifts,
                                                         old_geometry.anchors.anchor_support(eligibility), lattice)
    return {"area": case["area"], "day": case["day"], "status": "scored_geometry", "offsets": shifts,
            "independent_swir2": metric, "panchromatic": actual, "sentinel_visible": case["raw_native_assets"]["B03"],
            "native_visible_geometry_receipts": {"B03": green, "B04": red}}


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    if inputs.SCORE_LOCK.exists():
        raise FileExistsError("The numerical inputs have already been frozen")
    plan = inputs.verified_plan()
    captured = inputs.read(inputs.INPUTS)
    verify_source(inputs.PLAN, captured["freeze_sha256"])
    aligned = inputs.by_date(inputs.read(inputs.aligned_pan.OUT)["dates"])
    quality = inputs.by_date(inputs.read(inputs.quality.OUT)["records"])
    DATA.mkdir(exist_ok=True)
    results = []
    for case in captured["dates"]:
        key = case["area"], case["day"]
        if case["status"] != "ok":
            row = {"area": key[0], "day": key[1], "status": "no_same_acquisition_optical_input", "reason": case["status"]}
        else:
            try:
                row = estimate(case, aligned[key], quality[key])
            except (OSError, ValueError, KeyError) as problem:
                row = {"area": key[0], "day": key[1], "status": "geometry_unavailable", "reason": str(problem)[:190]}
        print(*key, row["status"], row.get("reason", len(row.get("independent_swir2", []))), flush=True)
        results.append(row)
    counts = {a: sum(r["area"] == a and r["status"] == "scored_geometry" for r in results) for a in plan["sites"]}
    write_json(OUT, {"freeze_sha256": checksum(inputs.PLAN), "numerical_optical_sha256": checksum(inputs.INPUTS),
                     "script_sha256": checksum(Path(__file__)), "candidate_product_scores_exposed": 0, "counts": counts,
                     "dates": results})


if __name__ == "__main__":
    run()
