"""Test red/broad-NIR subpixel information with independently observed MSI B8A."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
from rasterio.warp import Resampling
from scipy import ndimage

import hls_v6_area_external as study
import hls_v6_blend_external as route
import hls_v6_blend_area_footprint as area
import hls_v6_blend_product as method
import hls_v6_joint_sampling as native
import hls_v6_paired_native_statistics as stats
from hls_v6_atmosphere import normal_factor, prepared_alternative
from hls_v6_inputs import RESULTS, write_json
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pan_sparse_transfer import SHIFTS
from hls_v6_pareto_case import NIRV_STATISTIC,metrics
from hls_v6_pareto_statistics import table
from hls_v6_spatial_response import remap


OUT = RESULTS / "PAN_AREA_SPECTRAL_DETAIL_DIAGNOSTICS.json"
RATIO = "existing_proportional_b08_variation"
ADDITIVE = "unit_additive_b08_variation"
LINEAR = "ordinary_b08_red_linear_detail"
CONTRAST = "difference_constrained_by_vegetation_contrast"
NEW_METHODS = (ADDITIVE, LINEAR, CONTRAST)


def interactions(wide, red, narrow, mask):
    features=np.stack((wide,red,narrow),axis=-1)
    deltas=[]
    for a in (0,1):
        axis=np.moveaxis(features,a,0)
        good=np.moveaxis(mask,a,0)
        deltas.append((axis[1:]-axis[:-1])[good[1:]&good[:-1]])
    return np.concatenate(deltas)


def spectral_weights(wide, red, narrow, mask):
    grad=interactions(wide,red,narrow,mask)
    grad=grad[np.isfinite(grad).all(axis=1)]
    if len(grad)<128:
        raise ValueError("Too few true native neighbor contrasts")
    scale=np.median(np.linalg.norm(grad[:,:2],axis=1))
    reliability=np.sqrt(np.minimum(1.,max(scale,1e-4)/np.maximum(np.linalg.norm(grad[:,:2],axis=1),1e-5)))
    linear=np.linalg.lstsq(grad[:,:2]*reliability[:,None],grad[:,2]*reliability,rcond=None)[0]
    span=grad[:,0]-grad[:,1]
    residual=grad[:,2]-grad[:,0]
    unit=float(np.dot(span*reliability,residual*reliability)/max(np.sum((span*reliability)**2),1e-10))
    c=max(unit,0.)
    return {ADDITIVE:np.array((1.,0.)), LINEAR:linear, CONTRAST:np.array((1.+c,-c))}, unit, len(grad)


def blocks(values):
    h,w=values.shape
    return values[:h//2*2,:w//2*2].reshape(h//2,2,w//2,2).transpose(0,2,1,3)


def artificial_scale(wide, red, narrow):
    src=[blocks(v) for v in (wide,red,narrow)]
    w,r,n=[p.mean(axis=(-1,-2)) for p in src]
    valid=np.isfinite(w+r+n)&(w>.03)&(n>.03)&(r>0.)
    yy,xx=np.indices(w.shape)
    q=2*(yy>=w.shape[0]//2)+(xx>=w.shape[1]//2)
    result=[]
    for i in range(4):
        take=(q==i)&valid
        allow=(q!=i)&valid&(ndimage.distance_transform_edt(q!=i,sampling=40.)>=400.)
        if not take.any() or allow.sum()<128:
            continue
        weights, sign, count=spectral_weights(w,r,n,allow)
        wd,rd=src[0][take]-w[take,None,None], src[1][take]-r[take,None,None]
        base=n[take,None,None]
        values={RATIO:src[0][take]*n[take,None,None]/w[take,None,None]}
        values.update({key:base+v[0]*wd+v[1]*rd for key,v in weights.items()})
        actual=src[2][take]
        result.append({"quadrant":i,"n_independent_native_20m":int(actual.size),
                       "training_neighbor_contrasts":count,"unrestricted_vegetation_coefficient":sign,
                       "actual_band8a_mae_by_method":{name:float(np.abs(values-actual).mean()) for name,values in values.items()}})
    return result


def observed(case):
    scale=case["wrs"]["quantization"]
    meta=case["alternate"]["metadata"]
    bands={k:v|{"radiometric_metadata":meta} for k,v in case["raw_native_assets"].items()}
    narrow,wide,red=[native.read(bands,scale,k) for k in ("B8A","B08","B04")]
    if wide[1]!=red[1]:
        raise ValueError("Two finer bands must be from the original aligned MSI grid")
    coarse={name:remap(v[0], v[1][1], v[1][2],*narrow[1],Resampling.average)
            for name,v in (("wide",wide),("red",red))}
    return narrow,wide,red,coarse


def reconstruct(narrow,wide,red,coarse,weights,baseline):
    n,grid20=narrow
    b,grid10=wide
    r,_=red

    def grow(a):
        return remap(a,grid20[1],grid20[2],*grid10,Resampling.nearest)

    w0,r0,n0=[grow(v) for v in (coarse["wide"],coarse["red"],n)]
    detail=weights[0]*(b-w0)+weights[1]*(r-r0)
    candidate=n0+detail
    finite=np.isfinite(baseline)&np.isfinite(candidate)
    quality=(candidate>.00005)&(candidate<1)
    count=remap((finite&quality).astype(float),grid10[1],grid10[2],*grid20,Resampling.average)
    retained=count>=1.-1e-10
    output=np.where(grow(retained.astype(float))==1.,candidate,baseline)
    integral=remap(output,grid10[1],grid10[2],*grid20,Resampling.average)
    support=retained&np.isfinite(n)&np.isfinite(integral)
    error=float(np.max(np.abs(integral[support]-n[support]))) if np.any(support) else None
    if error is None or error>1e-7:
        raise ValueError("Replacing subpixel variation must retain the entire observed 20 m parent")
    return output, {"conserved_footprints":int(support.sum()),"max_recombined_mean_error":error}


def inspect(case, directions, published):
    narrow,wide,red,coarse=observed(case)
    n,g20=narrow
    low_w,low_r=coarse["wide"],coarse["red"]
    visible=np.isfinite(n+low_w+low_r)&(n>.03)&(low_w>.03)&(low_r>0)
    weights,sign,count=spectral_weights(low_w,low_r,n,visible)
    legacy,_=native.conserved_sharpen(wide[0],wide[1],n,g20)
    same_scale=artificial_scale(low_w,low_r,n)
    optical,_,_,_,_,_,platform=prepared_alternative(case["alternate"],case)
    raw,truth,grid,former,_,real,geometry,atmos,native_fields,_,_=area.prepare_transfer(case,directions)
    normal=SHIFTS[platform][1][0]*normal_factor(optical,"B8A")
    reference=remap(n,g20[1],g20[2],*grid,Resampling.average)
    altered={}
    conserved={}
    for key, values in weights.items():
        precise,one=reconstruct(narrow,wide,red,coarse,values,legacy)
        projection=area.area_footprint(case["wrs"],grid,(precise,*wide[1][1:]),(0.,0.))
        altered[key]=area.replace_nir(native_fields,raw[...,1]+normal*(projection-reference))
        conserved[key]=one
    altered[area.AREA_NO_WARP]=native_fields
    y,x=np.indices(grid[0])
    fold_key=2*(y>=grid[0][0]//2)+(x>=grid[0][1]//2)
    result=[]
    for original in published["overlap_folds"]:
        q=original["quadrant"]
        extent=fold_key==q
        receiver=extent&real
        pool=real&(ndimage.distance_transform_edt(~extent,sampling=30.)>=600.)
        rows=method.thin(pool,8)
        i=method.space_filling_indices(rows,32)
        ties=tuple(axis[i] for axis in rows)
        labels=truth[ties]
        priority=1./(1.+(((former[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        _,_,warped,diff=geometry[q//2]
        base=method.fit(warped,diff,ties,receiver,labels,priority).prediction.clip(.00005,1.)
        scores={}
        for key,band in altered.items():
            value=method.fit(band,atmos,ties,receiver,labels,priority)
            changed=estimate_ratio(value,value,False)[0].clip(.00005,1.)
            scores[key]=metrics(.5*(base+changed),truth[receiver])
        previous=original["limited_donor_scores"]["32"]
        study.recompare(previous[area.AREA_NO_WARP],scores[area.AREA_NO_WARP])
        scores[area.AREA_MEASURED]=previous[area.AREA_MEASURED]
        result.append({"quadrant":q,"n":int(receiver.sum()),"limited_donor_scores":{"32":scores}})
    return {"site":published["site"],"area":published["area"],"day":published["day"],
            "overlap_folds":result, "same_sensor_40_to_observed_20m":same_scale,"source_weights":{k:v.tolist() for k,v in weights.items()},
            "observable_unconstrained_vegetation_slope":sign,"n_observable_neighbors":count,"native_conservation":conserved}


def run():
    old=json.loads(study.OUT.read_bytes())
    with study.alternate_paths():
        _,inputs,geometry=route.cases()
    cases=[]
    for row in old["all_frozen_dates"]:
        if row["overlap_folds"]:
            key=row["site"],row["day"]
            cases.append(inspect(inputs[key],geometry["measured"][":".join(key)],row))
            print(key, cases[-1]["observable_unconstrained_vegetation_slope"],flush=True)
    paired={}
    for name in NEW_METHODS:
        with patch.multiple(stats,CANDIDATE=name,METRICS=stats.METRICS+(NIRV_STATISTIC,)):
            paired[name]=stats.robust_summary(table(cases))
    scale20={}
    for name in NEW_METHODS:
        value=[fmean(v["actual_band8a_mae_by_method"][RATIO]-v["actual_band8a_mae_by_method"][name]
                     for v in r["same_sensor_40_to_observed_20m"]) for r in cases if r["same_sensor_40_to_observed_20m"]]
        scale20[name]={"mean_mae_gain":fmean(value),"positive_dates":sum(x>0 for x in value),"dates":len(value)}
    result={"scope":"two revealed areas; observed MSI 20 m diagnostic and actual same-date held-out L30",
            "source_freeze_sha256":old["freeze_sha256"],"paired_hls":paired,"paired_actual_msi_20m":scale20,"rows":cases}
    write_json(OUT,result)
    print(scale20,flush=True)
    for name in NEW_METHODS:
        print(name,{k:{m:(v["gain_over_control"],v["n_dates_won"]) for m,v in effect.items() if m in ("ndvi_mae","nir_mae","nirv_mae")}
                    for k,effect in paired[name]["contrasts_to_primary_method"].items() if k in (area.AREA_NO_WARP,area.AREA_MEASURED)},flush=True)


if __name__=="__main__":
    run()
