"""Measure whether actual wider NIR detail predicts narrower NIR detail across scale."""

from contextlib import contextmanager
import json
from statistics import fmean

from affine import Affine
import numpy as np
import pandas as pd
from rasterio.enums import Resampling
from scipy import ndimage

import hls_v6_joint_sampling as joint
import hls_v6_pan_geographic_validation as exterior
from hls_v6_inputs import RESULTS, write_json
from hls_v6_paired_native_statistics import METRICS, date_table
from hls_v6_pan_sparse_transfer import PROPOSED, assess
from hls_v6_spatial_response import remap


OUT = RESULTS/"NIR_SCALE_VALIDATION_DEVELOPMENT.json"
ORIGINAL = joint.conserved_sharpen
MODES = ("resolved_detail_with_fixed_global_gain", "resolved_detail_verified_across_scales")
CHOICE = MODES[1]


def covariance_terms(wide, narrow, valid, selected):
    crop = valid & selected
    count = ndimage.uniform_filter(crop.astype(float), size=15)
    product = ndimage.uniform_filter(np.where(crop, wide*narrow, 0), size=15)
    squared = ndimage.uniform_filter(np.where(crop, wide*wide, 0), size=15)
    covariance = np.divide(product,count,out=np.zeros_like(product),where=count>.08)
    energy = np.divide(squared,count,out=np.zeros_like(squared),where=count>.08)
    return np.clip(covariance/(energy+.003**2),0,2)


def potential_detail(w, w_grid, n, n_grid, mode):
    base, receipt = ORIGINAL(w, w_grid, n, n_grid)
    wide_pair = remap(w,w_grid[1],w_grid[2],*n_grid,Resampling.average)
    parent = tuple((size+1)//2 for size in n_grid[0]), n_grid[1]*Affine.scale(2),n_grid[2]
    high = []
    for data in (wide_pair,n):
        low = remap(data,n_grid[1],n_grid[2],*parent,Resampling.average)
        high.append(data-remap(low,parent[1],parent[2],*n_grid,Resampling.nearest))
    dw,dn = high
    valid = np.isfinite(dw)&np.isfinite(dn)&(wide_pair>.03)&(n>.03)
    yy,xx = np.indices(n_grid[0])
    group = ((yy//2+xx//2)%2).astype(bool)
    errors = np.zeros(n_grid[0])
    for fold in (True,False):
        slope = covariance_terms(dw,dn,valid,group!=fold)
        choose = valid&(group==fold)
        errors[choose] = (dn[choose]-slope[choose]*dw[choose])**2
    old_energy = ndimage.uniform_filter(np.where(valid,dn**2,0),size=15)
    test_energy = ndimage.uniform_filter(errors,size=15)
    confidence = np.clip(np.divide(old_energy-test_energy,old_energy,out=np.zeros_like(old_energy),where=old_energy>1e-10),0,1)
    if mode==MODES[0]:
        beta = np.clip(np.sum(dw[valid]*dn[valid])/(np.sum(dw[valid]**2)+valid.sum()*.003**2),0,2)
        gains = np.full_like(n,beta)
    else:
        gains = covariance_terms(dw,dn,valid,np.ones_like(valid))*confidence
    fallback = np.divide(n,wide_pair,out=np.zeros_like(n),where=(wide_pair>.03)&np.isfinite(n))
    gains = np.where(valid,gains,fallback)
    source = [remap(field,n_grid[1],n_grid[2],*w_grid,Resampling.nearest) for field in (n,wide_pair,gains)]
    new = np.where(np.isfinite(base),source[0]+source[2]*(w-source[1]),np.nan)
    if not np.array_equal(np.isfinite(base),np.isfinite(new)):
        raise ValueError("New observed transfer changes native scene availability")
    recombined = remap(new,w_grid[1],w_grid[2],*n_grid,Resampling.average)
    original_valid = np.isfinite(recombined)&np.isfinite(n)
    closure = float(np.max(abs(n[original_valid]-recombined[original_valid])))
    if closure>1e-7:
        raise ValueError("Narrow-band change fails conservation of actual 20 m reflectance")
    details = {"method":mode,"scale_validation_cells":int(valid.sum()),
               "cross_validated_error_before":float(np.sqrt(np.mean(dn[valid]**2))),
               "cross_validated_error_after":float(np.sqrt(np.mean(errors[valid]))),
               "retained_slope_b10_b50_b90":np.quantile(gains[valid],[.10,.50,.90]).tolist(),
               "actual_native_support_cells":receipt["actual_native_support_cells"],"max_20m_recombination_error":closure}
    return new,details


@contextmanager
def test_transfer(mode):
    old=joint.conserved_sharpen
    joint.conserved_sharpen=lambda *v:potential_detail(*v,mode=mode)
    try:
        yield
    finally:
        joint.conserved_sharpen=old


def compare_scene(case, official, measurement, spectral):
    folds = [{"quadrant":z["quadrant"],"limited_donor_scores":{"32":dict(z["limited_donor_scores"]["32"])},"n":z["n"]}
             for z in official["overlap_folds"]]
    estimates = {}
    for mode in MODES:
        with test_transfer(mode):
            trial=assess(case,measurement,spectral,guarded=False)
        if [(r["quadrant"],r["n"]) for r in folds] != [(r["quadrant"],r["n"]) for r in trial["folds"]]:
            raise ValueError("The physically conservative contrast needs exactly the archived support")
        estimates[mode]=trial["physical_conservation"]
        for old,new in zip(folds,trial["folds"],strict=True):
            old["limited_donor_scores"]["32"][mode] = new["metrics"][PROPOSED]
    return {"area":official["area"],"day":official["day"],"overlap_folds":folds,"grade":estimates}


def run():
    original=json.loads(exterior.OUT.read_bytes())
    raw={(r["area"],r["day"]):r for r in json.loads(exterior.HLS_INPUTS.read_bytes())["dates"]}
    pan=json.loads(exterior.OBSERVATIONS.read_bytes())["diagnostics"]
    spectral=pd.read_csv(exterior.REFERENCE)
    cases=[]
    for r in original["all_frozen_dates"]:
        if not r["overlap_folds"]:
            continue
        key=r["site"],r["day"]
        actual=compare_scene(raw[key],r,pan[":".join(key)],spectral)
        cases.append(actual)
        rows=actual["overlap_folds"]
        print(key,[(s,fmean(w["limited_donor_scores"]["32"][s]["ndvi_mae"] for w in rows)) for s in MODES],flush=True)
    table=date_table(cases,32)
    aggregate=exterior.summarize(table,CHOICE)
    write_json(OUT,{"scope":"opened third-wave geography, used only for development; strict same support and budget",
                    "basis":"20 m observed narrow-band detail, using actual 40-to-20 m spatially split check", 
                    "original_geographic_freeze_sha256":original["freeze_sha256"],"dates":table,
                    "self_supervised_geometric_evidence":[{"date":r["day"],"area":r["area"],"metrics":r["grade"]} for r in cases],
                    "paired_summary":aggregate})
    print([(k, [round(v[m],8) for m in METRICS]) for k,v in sorted(aggregate["mean_date_scores"].items(),key=lambda v:v[1]["ndvi_mae"])],flush=True)


if __name__ == "__main__":
    run()
