"""Measure red-band headroom from independent observed Landsat PAN contrast."""

import json
from statistics import fmean

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage, stats

import hls_v6_joint_sampling as joint
import hls_v6_pan_geographic_validation as third
from hls_v5_bandpass import ndvi
from hls_v6_atmosphere import prepared_alternative
from hls_v6_inputs import ROOT,RESULTS,write_json
from hls_v6_overlap_transfer import thin
from hls_v6_paired_native_statistics import date_table
from hls_v6_pan_registration_probe import open_raster
from hls_v6_pan_sparse_transfer import displacement_prior,shifted
from hls_v6_radiometric_tie_diagnostic import pooled_mix
from hls_v6_sparse_support import area_stats,space_filling_indices
from hls_v6_spatial_response import remap


OUTPUT = RESULTS/"PAN_RED_OBSERVATION_HEADROOM.json"
CURRENT = "native_pooled_without_receiver_pan_radiance"
PRIORS = ("constrained_pan_red_correction", "ordinary_same_pan_robust_slope", "pan_with_red_structure_share")


def normalize_contrast(x, sigma=3):
    observed=np.isfinite(x)
    coverage=ndimage.gaussian_filter(observed.astype(float),sigma)
    value=ndimage.gaussian_filter(np.where(observed,x,0),sigma)
    smooth=np.divide(value,coverage,out=np.full_like(x,np.nan),where=coverage>.92)
    return x-smooth


def cov_slope(a,b):
    if not len(a) or np.std(a)<1e-7:
        return 0.
    a=a-float(np.median(a))
    b=b-float(np.median(b))
    cap=float(np.quantile(abs(a),.95))
    wc=np.minimum(1.,cap/np.maximum(abs(a),1e-8))
    return float(np.sum(wc*a*b)/np.maximum(np.sum(wc*a*a),1e-12))


def features(r, pan, green):
    source,_,alternate,eligible,_,_,camera=prepared_alternative(r["alternate"],r)
    native = {"B03":green,**r["raw_native_assets"]}
    optics={b:joint.read(native,r["wrs"]["quantization"],b) for b in ("B03","B04","B8A")}
    template=next(a for a in r["layers"] if a["side"]=="s" and a["band"]=="B04")
    with rasterio.open(ROOT/template["path"]) as f:
        grid=f.shape,f.transform,f.crs
    real,p_grid=open_raster(pan,"p_bands",1)
    mask,m_grid=open_raster(pan,"p_mask",1)
    if p_grid!=m_grid:
        raise ValueError("Pan and validity support differ")
    real=np.where((mask==0)&(real>-10000),real*.0001,np.nan)
    p30=remap(real,p_grid[1],p_grid[2],*grid,Resampling.average)
    native_reflectance={key:remap(z,frame[1],frame[2],*grid,Resampling.average) for key,(z,frame) in optics.items() if key!="B8A"}
    observed_red=np.stack((source["s","B04"],source["s","B8A"]),axis=-1)
    observed_oli=np.stack((source["l","B04"],source["l","B05"]),axis=-1)
    alt=np.stack((alternate["B04"],alternate["B8A"]),axis=-1)
    return source,optics,grid,eligible,normalize_contrast(p30),native_reflectance,observed_red,observed_oli,alt,camera


def take_case(r, panchromatic, geometric, green):
    a, opt, grid, eligible, pan, remitted, official, truth, alt,camera=features(r,panchromatic,green)
    qy,qx=np.indices(grid[0]); zones=2*(qy>=grid[0][0]//2)+(qx>=grid[0][1]//2)
    optics=opt["B04"],opt["B8A"]
    choices=[]
    for block in range(4):
        movement=geometric[block//2]["measurement_shift_row_col_metres"]
        red_green=np.stack((remitted["B04"],remitted["B03"]),axis=-1)
        aligned=shifted(red_green,movement,grid[1].a)
        red, visible=(normalize_contrast(aligned[:,:,i]) for i in (0,1))
        proxy=.52*red+.48*visible
        native_prior=official+displacement_prior(movement,grid,a,camera,r["wrs"],optics,optics)
        mismatch=shifted(alt-official,movement,grid[1].a)
        same=eligible&np.isfinite(pan)&np.isfinite(proxy)&np.isfinite(native_prior).all(axis=-1)&np.isfinite(mismatch).all(axis=-1)
        receiver=same & (zones==block)
        apart=same & (ndimage.distance_transform_edt(zones!=block,sampling=30)>=600)
        if receiver.sum()<100 or not apart.any():
            continue
        rc=thin(apart,8)
        if len(rc[0])<32:
            continue
        sel=space_filling_indices(rc,32)
        ties=tuple(x[sel] for x in rc)
        labs=truth[ties]
        # The cross-instrument contrast scale uses independent observed PAN and MSI only.
        scale=np.clip(cov_slope(pan[apart],proxy[apart]),.1,4.)
        information=scale*pan-proxy
        capture_delta=native_prior[ties]-official[ties]
        certainty=1/(1+((capture_delta/[.003,.010])**2).mean(axis=1))
        donor_base=native_prior[ties]
        receiver_base=native_prior[receiver]
        uncorrected=pooled_mix(donor_base,mismatch[ties],receiver_base,mismatch[receiver],labs,certainty)
        pool_folds=np.arange(len(labs))%4
        residual=np.full(len(labs),np.nan)
        for split in range(4):
            learning=pool_folds!=split
            evaluation=~learning
            value=pooled_mix(donor_base[learning],mismatch[ties][learning],donor_base[evaluation],mismatch[ties][evaluation],
                             labs[learning],certainty[learning]);
            residual[evaluation]=labs[evaluation,0]-value[:,0]
        independent_pan=information[ties]
        b=cov_slope(independent_pan,residual)
        c0=float(np.median(independent_pan))
        target=information[receiver]-c0
        r2=ndimage.uniform_filter(np.where(np.isfinite(red),red**2,0),9)
        g2=ndimage.uniform_filter(np.where(np.isfinite(visible),visible**2,0),9)
        ratio=r2/(r2+g2+1e-5)
        stem={CURRENT:uncorrected,"official":official[receiver]}
        for name,slope in zip(PRIORS,(np.clip(b,0,1.7),b,ratio[receiver]*np.clip(b,0,1.7)),strict=True):
            outcome=uncorrected.copy(); outcome[:,0]+=slope*target
            stem[name]=outcome
        actual=truth[receiver]
        e=actual[:,0]-uncorrected[:,0]
        oracle_slope=cov_slope(target,e)
        ideal=uncorrected.copy(); ideal[:,0]+=oracle_slope*target
        correlation=float(stats.spearmanr(target,e).statistic)
        stats_observation={"reserved_reference_cells":int(receiver.sum()),"reference_informed_feasible_correction_mae":area_stats(ideal,actual),
                           "raw_broad_panchromatic_residual_red_spearman":correlation if np.isfinite(correlation) else None,
                           "observed_pan_response_to_proxy":float(scale),"shape_stabilized_donor_slope":float(b),
                           "reference_informed_slope":float(oracle_slope)}
        choices.append({"quadrant":block,"limited_donor_scores":{"32":{k:area_stats(v,actual) for k,v in stem.items()}},
                        "orbital_observation":stats_observation})
    return choices


def run():
    inputs=json.loads(third.HLS_INPUTS.read_bytes())["dates"]
    pan=json.loads(third.PAN_INPUTS.read_bytes())["raw_panchromatic_sources"]
    raw=json.loads(third.OBSERVATIONS.read_bytes())
    cohorts=third.locked(False)["group_by_site"]
    results=[]
    for row in inputs:
        area,d=row["area"],row["day"]
        key=f"{area}:{d}"
        if row["status"]!="ok" or key not in raw["diagnostics"]:
            continue
        valid=take_case(row,pan[area]["days"][d],raw["diagnostics"][key],raw["green_sources"][key])
        print(area,d,len(valid),flush=True)
        results.append({"area":cohorts[area],"site":area,"day":d,"overlap_folds":valid})
    dates=date_table(results,32)
    averages=third.summarize(dates,PRIORS[0])
    no_refs=[g["orbital_observation"] for r in results for g in r["overlap_folds"]]
    coefficients=[r["raw_broad_panchromatic_residual_red_spearman"] for r in no_refs if r["raw_broad_panchromatic_residual_red_spearman"] is not None]
    physical={"mean_scored_field_residual_spearman":fmean(coefficients) if coefficients else None,
              "reference_informed_cohort_slope_mean_date_ndvi":fmean(fmean(x["orbital_observation"]["reference_informed_feasible_correction_mae"]["ndvi_mae"]
                 for x in r["overlap_folds"]) for r in results if r["overlap_folds"])}
    write_json(OUTPUT,{"role":"after frozen trial, development only; same 32-donor treatment and L30 receiver data kept out of the estimators",
                       "actual_15m_observing_system":"Landsat PAN TOA from LS2S2 archive",
                       "rows":results,"date_mean_scores":averages,"oracle_holdout_reference_only":physical})
    print(physical,averages["n_dates"],averages["mean_date_scores"],flush=True)


if __name__=="__main__":
    run()
