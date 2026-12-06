"""Compute exact native WRS pixel overlaps independently of the GDAL area resampler."""

import json

from affine import Affine
import numpy as np
from rasterio.crs import CRS
from rasterio.warp import Resampling

import hls_v6_area_external as area
import hls_v6_blend_external as route
import hls_v6_joint_sampling as msi
from hls_v6_blend_portable import representative_dates
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_OPERATOR_RECOMPUTATION.json"


def overlaps(grid, tri_grid, count=21):
    transform, projected = grid[1:]
    wrs, target = tri_grid
    if (projected != target or transform.b != 0 or transform.d != 0 or wrs.b != 0
            or wrs.d != 0 or wrs.a != 30 or wrs.e != -30):
        raise ValueError("This exact rectangle verification requires a shared north-up coordinate system")
    center = transform*(grid[0][1]/2, grid[0][0]/2)
    cx, cy = ~wrs * center
    r0, c0 = round(cy)-count//2, round(cx)-count//2
    test_transform = wrs * Affine.translation(c0, r0)
    return (count, count), test_transform, target


def exact_rectangular_average(values, transform, test_grid):
    shape, out, _ = test_grid
    comparisons = np.full(shape, np.nan)
    cover = np.zeros(shape)
    for row, col in np.ndindex(shape):
        x0,y1 = out*(col,row)
        x1,y0 = out*(col+1,row+1)
        left, top = ~transform*(x0,y1)
        right, bottom = ~transform*(x1,y0)
        rows = np.arange(int(np.floor(top)), int(np.ceil(bottom)))
        cols = np.arange(int(np.floor(left)), int(np.ceil(right)))
        if min(rows[0],cols[0])<0 or rows[-1]>=values.shape[0] or cols[-1]>=values.shape[1]:
            continue
        span_x = np.maximum(0., np.minimum(cols+1,right)-np.maximum(cols,left))*abs(transform.a)
        span_y = np.maximum(0., np.minimum(rows+1,bottom)-np.maximum(rows,top))*abs(transform.e)
        intersection = span_y[:,None]*span_x[None,:]
        signal = values[np.ix_(rows,cols)]
        support = np.isfinite(signal) & (intersection>0)
        denominator = float(intersection[support].sum())
        cover[row,col] = denominator
        if denominator>0:
            comparisons[row,col] = np.sum(signal[support]*intersection[support])/denominator
    return comparisons,cover


def numerical_witness(case):
    q = case["wrs"]
    radiometric = case["alternate"]["metadata"]
    inputs = {name: entry | {"radiometric_metadata":radiometric} for name,entry in case["raw_native_assets"].items()}
    verify_source(ROOT/radiometric, case["alternate"]["xml_sha256"])
    wide, wide_grid = msi.read(inputs,q["quantization"],"B08")
    narrow, narrow_grid = msi.read(inputs,q["quantization"],"B8A")
    detail, _ = msi.conserved_sharpen(wide,wide_grid,narrow,narrow_grid)
    wrs=Affine(*q["native_wrs_transform"][:6])
    crs=CRS.from_epsg(q["native_wrs_epsg"])
    audit={}
    for name,data,grid in (("B8A_original",narrow,narrow_grid),("B8A_reconstructed",detail,wide_grid)):
        test = overlaps(grid,(wrs,crs))
        analytic, cover = exact_rectangular_average(data,grid[1],test)
        full = cover>=900.-1e-6
        raw = remap(data,grid[1],grid[2],*test,Resampling.average)
        if int(full.sum())<100:
            raise ValueError("Insufficient physical support for independent area validation")
        sample_error=float(np.max(np.abs(analytic[full]-raw[full])))
        if sample_error>1e-8:
            raise ValueError("The area operator does not match direct geometric overlap")
        contextual = remap(data,grid[1],grid[2],*test,Resampling.bilinear)
        audit[name]={"finite_complete_30m_wrs_pixels":int(full.sum()),
                     "observed_operator_vs_hand_computed_max_error":sample_error,
                     "absolute_area_vs_bilinear_difference":float(np.mean(np.abs(raw[full]-contextual[full])))}
    return audit


def run():
    report=json.loads(area.OUT.read_bytes())
    with area.alternate_paths():
        _, windows, _=route.cases()
    samples={region:{"day":r["day"],"compared":numerical_witness(windows[r["site"],r["day"]])}
             for region,r in representative_dates(report).items()}
    write_json(OUT,{"freeze_sha256":report["freeze_sha256"], "raw_source_geometry_witnesses":samples})
    print(samples,flush=True)


if __name__=="__main__":
    run()

