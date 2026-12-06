"""Test independent Landsat B5 detector-response weights on the existing spatial support."""

import json
from contextlib import closing
from statistics import fmean
from unittest.mock import patch

from affine import Affine
import numpy as np
import openpyxl
from pyproj import Proj, Transformer
from rasterio.crs import CRS
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage
from scipy.signal import fftconvolve

import hls_v6_area_external as study
import hls_v6_blend_area_footprint as area
import hls_v6_blend_external as route
import hls_v6_blend_product as fit
import hls_v6_joint_sampling as native
import hls_v6_paired_native_statistics as stats
from hls_v6_atmosphere import normal_factor, prepared_alternative
from hls_v6_inputs import RESULTS, R6, write_json
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pan_sparse_transfer import SHIFTS
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table
from hls_v6_spatial_response import remap
from hls_v5_products import checksum


OUT = RESULTS / "PAN_AREA_DETECTOR_RESPONSE_DIAGNOSTIC.json"
XLSX = R6 / "usgs_oli_prelaunch_lsf.xlsx"
DETECTOR = "measured_detector_shape_of_narrow_nir"
GAUSSIAN = "same_spread_isotropic_gaussian_shape"
USGS_L8 = "https://www.usgs.gov/landsat-missions/spatial-performance-landsat-8-instruments"
USGS_L9 = "https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/TS_2-3_L9%20Geometry_MChoate.pdf"
ACROSS_L9, ALONG_L9 = .034, .030
SUPPORT_RADIUS = 66.


def laboratory_shapes():
    with closing(openpyxl.load_workbook(XLSX, data_only=True, read_only=True)) as workbook:
        rows = list(workbook["OLI PSF Summary"].values)
    if tuple(rows[1][x] for x in (1,6,15,20)) != ("meters","B5","meters","B5"):
        raise ValueError("The measured workbook must contain independent along- and across-track B5 response")
    response = []
    for x,y in ((1,6),(15,20)):
        t,y = np.asarray([[r[x],r[y]] for r in rows[2:] if isinstance(r[x],(int,float)) and isinstance(r[y],(int,float))]).T
        y = np.maximum(y,0)
        if (np.diff(t)<=0).any():
            raise ValueError("The original test distances must be ordered")
        y /= np.trapezoid(y,t)
        response.append((t,y))
    return response


def sensor_shape(calibration, platform):
    if platform=="landsat-8":
        return calibration
    if platform!="landsat-9":
        raise ValueError("Both the template and flight-slope constraints must be verified for the requested sensor")
    adjusted=[]
    for (x,y), edge_slope in zip(calibration,(ACROSS_L9,ALONG_L9),strict=True):
        factor=float(np.interp(0.,x,y))/edge_slope
        adjusted.append((x*factor,y/factor))
    return adjusted


def observation_axis(optical, grid):
    view=optical["l","VZA"]
    bearing=optical["l","VAA"]
    good=np.isfinite(view)&np.isfinite(bearing)&(view>=.75)&(view<=12.)
    if not good.any():
        return None
    angles=np.deg2rad(bearing[good])
    axis=.5*np.arctan2(np.sin(2*angles).mean(),np.cos(2*angles).mean())
    shape, affine, crs = grid
    x,y=affine*(shape[1]/2,shape[0]/2)
    longitude,latitude=Transformer.from_crs(crs,4326,always_xy=True).transform(x,y)
    convergence=Proj(crs).get_factors(longitude,latitude).meridian_convergence
    return axis-np.deg2rad(convergence)


def wrs_crop(item, grid):
    shape, transform, crs=grid
    source_crs=CRS.from_epsg(item["native_wrs_epsg"])
    full=Affine(*item["native_wrs_transform"][:6])
    x0,y0,x1,y1=transform_bounds(crs,source_crs,*array_bounds(*shape,transform))
    area_window=from_bounds(x0-120,y0-120,x1+120,y1+120,transform=full)
    r,c=int(np.floor(area_window.row_off)),int(np.floor(area_window.col_off))
    win=(int(np.ceil(area_window.row_off+area_window.height))-r,
         int(np.ceil(area_window.col_off+area_window.width))-c)
    return win,full*Affine.translation(c,r),source_crs


def kernel(xphase, yphase, axis, shape, *, gaussian):
    offsets=np.arange(-7,8)
    east,north=np.meshgrid(10*(offsets+.5-xphase),-10*(offsets+.5-yphase))
    half_mass=0.
    result=np.zeros(east.shape)
    across,along=shape
    same_variance=fmean(float(np.trapezoid(x*x*y,x)) for x,y in shape)
    for dx in (-3.75,-1.25,1.25,3.75):
        for dy in (-3.75,-1.25,1.25,3.75):
            x,y=east+dx,north+dy
            lateral=x*np.sin(axis)+y*np.cos(axis)
            forward=-x*np.cos(axis)+y*np.sin(axis)
            if gaussian:
                sample=np.exp(-(x*x+y*y)/(2*same_variance))/(2*np.pi*same_variance)
            else:
                sample=np.interp(lateral,*across,left=0.,right=0.)*np.interp(forward,*along,left=0.,right=0.)
            where=(abs(lateral)<=SUPPORT_RADIUS)&(abs(forward)<=SUPPORT_RADIUS)
            result+=np.where(where,sample,0.)
            half_mass+=float(sample[where].sum())
    if half_mass<=0.:
        raise ValueError("The same physical sampling must have nonzero response")
    return result/half_mass


def project(case, grid, image, shape, axis):
    original, transform, crs=image
    target=wrs_crop(case["wrs"],grid)
    base=area.area_footprint(case["wrs"],grid,image,(0.,0.))
    if target[2]!=crs or transform.a!=10 or transform.e!=-10 or axis is None:
        return {DETECTOR:base,GAUSSIAN:base},{"wrs_shared_native_utm":target[2]==crs,"have_look_axis":axis is not None,
                                               "valid_weighted_grid_fraction":0.}
    rows,cols=np.indices(target[0])
    cx,cy=target[1]*(cols+.5,rows+.5)
    sx,sy=~transform*(cx,cy)
    ix,iy=np.floor(sx+1e-9).astype(int),np.floor(sy+1e-9).astype(int)
    px,py=sx-ix,sy-iy
    if np.ptp(px)>1e-7 or np.ptp(py)>1e-7:
        raise ValueError("Expected a common fractional phase on colocated 10 and 30 m UTM grids")
    inside=(ix>=0)&(iy>=0)&(ix<original.shape[1])&(iy<original.shape[0])
    keep=np.isfinite(original)
    data=np.where(keep,original,0.)
    output={}
    support=[]
    for name, gaussian in ((DETECTOR,False),(GAUSSIAN,True)):
        response=kernel(float(px[0,0]),float(py[0,0]),axis,shape,gaussian=gaussian)
        den=fftconvolve(keep.astype(float),response[::-1,::-1],mode="same")
        num=fftconvolve(data,response[::-1,::-1],mode="same")
        valid=keep&(den>=.995)
        mids=np.full(original.shape,np.nan)
        mids[valid]=num[valid]/den[valid]
        wrs=np.full(target[0],np.nan)
        wrs[inside]=mids[iy[inside],ix[inside]]
        sample=remap(wrs,target[1],target[2],*grid,Resampling.cubic)
        available=np.isfinite(sample)
        output[name]=np.where(available,sample,base)
        support.append(float(available.mean()))
    return output,{"wrs_shared_native_utm":True,"have_look_axis":True,
                   "cross_track_axis_grid_degrees":float(np.rad2deg(axis)),"valid_weighted_grid_fraction":min(support)}


def evaluate(case, archived, geometry, calibration):
    fields=area.prepare_transfer(case,geometry)
    raw,actual,grid,former,_,real,frames,alt0,native_0,_,_=fields
    optical,_,_,_,_,_,camera=prepared_alternative(case["alternate"],case)
    m=case["wrs"]
    assets={name:row|{"radiometric_metadata":case["alternate"]["metadata"]} for name,row in case["raw_native_assets"].items()}
    (low,low_grid),(high,high_grid)=(native.read(assets,m["quantization"],k) for k in ("B8A","B08"))
    detail,_=native.conserved_sharpen(high,high_grid,low,low_grid)
    nominal=remap(low,low_grid[1],low_grid[2],*grid,Resampling.average)
    shape=sensor_shape(calibration,case["landsat_platform"])
    responses,available=project(case,grid,(detail,*high_grid[1:]),shape,observation_axis(optical,grid))
    unit=SHIFTS[camera][1][0]*normal_factor(optical,"B8A")
    frames_to_score={k:area.replace_nir(native_0,raw[...,1]+unit*(values-nominal)) for k,values in responses.items()}
    frames_to_score[area.AREA_NO_WARP]=native_0
    rr,cc=np.indices(grid[0])
    quadrants=2*(rr>=grid[0][0]//2)+(cc>=grid[0][1]//2)
    folds=[]
    for locked in archived["overlap_folds"]:
        i=locked["quadrant"]
        block=quadrants==i
        test=real&block
        locations=fit.thin(real&(ndimage.distance_transform_edt(~block,sampling=30)>=600),8)
        picked=fit.space_filling_indices(locations,32)
        ties=tuple(p[picked] for p in locations)
        labels=actual[ties]
        weights=1/(1+(((former[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        _,_,coarse,delta=frames[i//2]
        common=fit.fit(coarse,delta,ties,test,labels,weights).prediction.clip(.00005,1.)
        output={}
        for name, grid_values in frames_to_score.items():
            w=fit.fit(grid_values,alt0,ties,test,labels,weights)
            spectrum=estimate_ratio(w,w,False)[0].clip(.00005,1.)
            output[name]=metrics(.5*(spectrum+common),actual[test])
        previous=locked["limited_donor_scores"]["32"]
        study.recompare(previous[area.AREA_NO_WARP],output[area.AREA_NO_WARP])
        output[area.AREA_MEASURED]=previous[area.AREA_MEASURED]
        folds.append({"quadrant":i,"n":locked["n"],"limited_donor_scores":{"32":output}})
    return {"area":archived["area"],"site":archived["site"],"day":archived["day"],"overlap_folds":folds,
            "measured_support":available}


def run():
    calibration=laboratory_shapes()
    original=json.loads(study.OUT.read_bytes())
    with study.alternate_paths():
        _,cases,geo=route.cases()
    rows=[]
    for row in original["all_frozen_dates"]:
        if not row["overlap_folds"]:
            continue
        key=(row["site"],row["day"])
        result=evaluate(cases[key],row,geo["measured"][":".join(key)],calibration)
        rows.append(result)
        print(key,result["measured_support"]["valid_weighted_grid_fraction"],flush=True)
    with patch.multiple(stats,CANDIDATE=DETECTOR,METRICS=stats.METRICS+(NIRV_STATISTIC,)):
        paired=stats.robust_summary(table(rows))
    result={"scope":"development after disclosure; two original test locations reused only for diagnostics",
            "freeze_sha256":original["freeze_sha256"],"tabulated_l8_source":USGS_L8,
            "tabulated_l8_sha256":checksum(XLSX),"l9_on_orbit_slope_source":USGS_L9,
            "l9_shape_scope":"same-design L8 template scaled to measured across/along edge slopes, not a measured L9 full curve",
            "fixed_tail_radius_m":SUPPORT_RADIUS,"paired":paired,"rows":rows}
    write_json(OUT,result)
    for k,v in paired["contrasts_to_primary_method"].items():
        print(k,{m:(s["gain_over_control"],s["n_dates_won"]) for m,s in v.items()},flush=True)


if __name__=="__main__":
    run()

