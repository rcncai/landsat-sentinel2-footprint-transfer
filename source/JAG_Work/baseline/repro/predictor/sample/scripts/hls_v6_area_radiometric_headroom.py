"""Determine whether real sparse ties correct the remaining narrow-band bias."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_external as study
import hls_v6_blend_area_footprint as area
import hls_v6_blend_external as route
import hls_v6_blend_product as base
import hls_v6_paired_native_statistics as stats
from hls_v6_inputs import RESULTS, write_json
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table
from hls_v6_radiometric_tie_diagnostic import bounded_radiometric_components


OUT = RESULTS / "PAN_AREA_NIR_TIE_HEADROOM.json"
OFFSET = "uncoupled_nir_atmospheric_offset"
GAIN = "uncoupled_nir_transmission_plus_atmospheric_offset"
TIE_SELECT = "gain_retained_on_independently_scored_donor_groups"
FIXED_FIT = "gain_tie_fit_red_fixed_to_area"
CANDIDATES=(OFFSET,GAIN,TIE_SELECT,FIXED_FIT)


def calibrate(source, dx, target, dy, labels, reliability, gain):
    return bounded_radiometric_components(source,dx,target,dy,labels,reliability,gain,True).clip(.00005,1.)


def optical_fold(native_series, coarse_series, reference, donors, receivers, weight):
    fields=(native_series,coarse_series)
    labels=reference[donors]
    activity=[]
    for data,atm in fields:
        chosen=base.fit(data,atm,donors,receivers,labels,weight)
        activity.append(chosen)
    unshifted, moved=activity
    native_spectrum=estimate_ratio(unshifted,unshifted,False)[0].clip(.00005,1.)
    return activity,.5*(native_spectrum+moved.prediction.clip(.00005,1.))


def average_calibrated(fits, gain, train=None):
    data=[]
    for r in fits:
        if train is None:
            measured,alt,labels,weight,target,target_delta=(r.source,r.delta,r.labels,r.weight,r.target,r.target_delta)
        else:
            measured,alt,labels,weight=r.source[train],r.delta[train],r.labels[train],r.weight[train]
            target,target_delta=r.source[~train],r.delta[~train]
        data.append(calibrate(measured,alt,target,target_delta,labels,weight,gain))
    return .5*(data[0]+data[1])


def headroom_teacher(truth, corrected, mask):
    """Separate a scene-common offset and relighting slope with a spatial holdout."""
    rr,cc=np.where(mask)
    zones=(rr//5+cc//5)%2
    outcome=[]
    for group in (0,1):
        chosen=zones==group
        if min(chosen.sum(),(~chosen).sum())<40:
            continue
        ref=truth[:,1]
        anchor=corrected[:,1]
        x,y=anchor[chosen],ref[chosen]-anchor[chosen]
        center=np.median(x)
        mean_error=np.median(y)
        shape=np.column_stack((np.ones(len(x)),x-center))
        gamma=np.linalg.lstsq(shape,y,rcond=None)[0]
        residual=(ref-anchor)[~chosen]
        prediction=gamma[0]+gamma[1]*np.clip(anchor[~chosen]-center,x.min()-center,x.max()-center)
        outcome.append({"offset_gain":float(np.mean(abs(residual))-np.mean(abs(residual-mean_error))),
                        "combined_gain":float(np.mean(abs(residual))-np.mean(abs(residual-prediction))),
                        "gain_coefficient":float(gamma[1])})
    return outcome


def choices(fits):
    groups = np.arange(32)%4
    differences=[]
    for k in range(4):
        donors = groups!=k
        a,b = (average_calibrated(fits, s, donors)[:,1] for s in (False, True))
        reference=fits[0].labels[~donors,1]
        differences.append(float(np.mean(abs(a-reference))-np.mean(abs(b-reference))))
    # Keep the extra slope only when the tie-side benefit exceeds its fold standard error.
    return fmean(differences)>np.std(differences,ddof=1)/np.sqrt(len(differences)),differences


def evaluate(case, archived, directions):
    raw,reference,grid,former,_,real,frames,alt0,native,_,_=area.prepare_transfer(case,directions)
    rr,cc=np.indices(grid[0])
    quadrants=2*(rr>=grid[0][0]//2)+(cc>=grid[0][1]//2)
    records=[]
    for fold in archived["overlap_folds"]:
        q=fold["quadrant"]
        coordinate=quadrants==q
        receiver=real&coordinate
        available=real&(ndimage.distance_transform_edt(~coordinate,sampling=30)>=600)
        places=base.thin(available,8)
        picked=base.space_filling_indices(places,32)
        ties=tuple(x[picked] for x in places)
        reliability=1./(1.+(((former[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        _,_,warped,delta=frames[q//2]
        fits,recorded=optical_fold((native,alt0),(warped,delta),reference,ties,receiver,reliability)
        y=reference[receiver]
        old=fold["limited_donor_scores"]["32"]
        locked=metrics(recorded,y)
        study.recompare(locked,old[area.AREA_NO_WARP])
        intercept,affine=(average_calibrated(fits, gain) for gain in (False,True))
        select,differences=choices(fits)
        candidate={
            OFFSET:np.column_stack((recorded[:,0],intercept[:,1])),
            GAIN:np.column_stack((recorded[:,0],affine[:,1])),
            TIE_SELECT:np.column_stack((recorded[:,0],affine[:,1] if select else intercept[:,1])),
            FIXED_FIT:affine,
        }
        scores={k:metrics(v,y) for k,v in candidate.items()}|{area.AREA_NO_WARP:locked,area.AREA_MEASURED:old[area.AREA_MEASURED]}
        records.append({"quadrant":q,"n":len(y),"limited_donor_scores":{"32":scores},
                        "cross_validated_gains_over_offset_inside_donor_groups":differences,"donors_supported_gain":bool(select),
                        "receiver_inspection_only":headroom_teacher(y,recorded,receiver)})
    return {"area":archived["area"],"site":archived["site"],"day":archived["day"],"overlap_folds":records}


def run():
    old=json.loads(study.OUT.read_bytes())
    with study.alternate_paths():
        _,inputs,geometry=route.cases()
    rows=[]
    for r in old["all_frozen_dates"]:
        if not r["overlap_folds"]:
            continue
        key=(r["site"],r["day"])
        rows.append(evaluate(inputs[key],r,geometry["measured"][":".join(key)]))
    evaluated=table(rows)
    paired={}
    for name in CANDIDATES:
        with patch.multiple(stats,CANDIDATE=name,METRICS=stats.METRICS+(NIRV_STATISTIC,)):
            paired[name]=stats.robust_summary(evaluated)
        print(name,{k:{m:(v["gain_over_control"],v["n_dates_won"]) for m,v in effect.items() if m in ("ndvi_mae","nir_mae","nirv_mae")}
                    for k,effect in paired[name]["contrasts_to_primary_method"].items() if k in (area.AREA_NO_WARP,area.AREA_MEASURED)},flush=True)
    diagnostics={}
    for name in ("offset_gain","combined_gain","gain_coefficient"):
        by_geography={}
        for a in old["regions"]:
            data=[fmean(t[name] for f in row["overlap_folds"] for t in f["receiver_inspection_only"])
                  for row in rows if row["area"]==a and any(f["receiver_inspection_only"] for f in row["overlap_folds"])]
            by_geography[a]={"daily_equal_mean":fmean(data),"positive_dates":sum(x>0 for x in data),"dates":len(data)}
        diagnostics[name]=by_geography
    print(diagnostics,flush=True)
    write_json(OUT,{"scope":"after disclosure, actual same-input 32 calibration points; oracle not deployed",
                    "source_freeze_sha256":old["freeze_sha256"],"paired_to_existing":paired,
                    "recalibration_teacher_held_150m_native_blocks":diagnostics,"rows":rows})


if __name__=="__main__":
    run()
