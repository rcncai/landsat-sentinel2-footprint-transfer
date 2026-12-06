"""Compare directly calibrated two-date NIRv changes on identical real donor locations."""

import json
from statistics import fmean

import numpy as np
from scipy import ndimage

import hls_v6_area_external as study
import hls_v6_blend_external as route
import hls_v6_blend_area_footprint as area
import hls_v6_blend_product as base
from hls_v6_area_nirv_intervals import OUT as INTERVALS, nirv, values_change
from hls_v6_area_radiometric_headroom import optical_fold
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import RESULTS,write_json


OUT=RESULTS/"PAN_AREA_NIRV_PAIRED_DONOR_DEVELOPMENT.json"
METHODS=("official","official_with_direct_change_offset","independently_calibrated_each_date",
         "area_support_with_direct_change_offset","ordinary_robust_temporal_affine")


def controlled_offset(reference, measured, recipient):
    return recipient + np.median(reference-measured)


def calibration_affine(truth, source, target):
    origin=np.median(source,axis=0)
    x=np.column_stack((np.ones(len(source)),source-origin))
    current=truth-np.median(truth)
    for _ in range(4):
        scale=max(.002,np.median(abs(current-np.median(current))))
        w=np.sqrt(np.minimum(1.,2.5*scale/np.maximum(abs(current),1e-9)))
        coef=np.linalg.lstsq(x*w[:,None],truth*w,rcond=None)[0]
        current=truth-x@coef
    clamped=np.clip(target,source.min(axis=0),source.max(axis=0))
    return coef[0]+(clamped-origin)@coef[1:]


def score_pair(area_id, first_day, second_day, cases, alignment, science):
    data=[]
    for day in (first_day,second_day):
        k=(area_id,day)
        row=science[k]
        data.append(area.prepare_transfer(cases[k],alignment[":".join(k)]))
    src1, actual1, g1, p1, ok1, real1, geom1, alt1, n1, *_=data[0]
    src2, actual2, g2, p2, ok2, real2, geom2, alt2, n2, *_=data[1]
    same_crs=g1[2]==g2[2] or same_projected_mapping(g1[2].to_wkt(),g2[2].to_wkt())
    if g1[:2]!=g2[:2] or not same_crs:
        return {"area":area_id,"dates":[first_day,second_day],"status":"native analysis grids differ"}
    real=real1&real2
    yy,xx=np.indices(real.shape)
    sector=2*(yy>=real.shape[0]//2)+(xx>=real.shape[1]//2)
    scored=[]
    for q in range(4):
        local=sector==q
        receiver=local&real
        support=real&(ndimage.distance_transform_edt(~local,sampling=30)>=600)
        anchors=base.thin(support,8)
        if not receiver.any() or len(anchors[0])<32:
            continue
        ind=base.space_filling_indices(anchors,32)
        ties=tuple(a[ind] for a in anchors)
        w=[]
        calibrated=[]
        for source,reality,priors,native,alt,trajectory in (
            (src1,actual1,p1,n1,alt1,geom1),(src2,actual2,p2,n2,alt2,geom2)
        ):
            support_prior=1/(1+(((priors[ties]-source[ties])/[.003,.010])**2).mean(axis=1))
            _,_,coarse,atmos=trajectory[q//2]
            _, fitted=optical_fold((native,alt),(coarse,atmos),reality,ties,receiver,support_prior)
            calibrated.append(nirv(fitted))
            w.append(.5*(native+coarse))
        reference=nirv(actual2[receiver])-nirv(actual1[receiver])
        label=nirv(actual2[ties])-nirv(actual1[ties])
        plain=nirv(src2[receiver])-nirv(src1[receiver])
        observation1=nirv(w[0][receiver])
        observation2=nirv(w[1][receiver])
        features=np.column_stack((nirv(src2[ties])-nirv(src1[ties]),.5*(nirv(src2[ties])+nirv(src1[ties]))))
        model=np.column_stack((plain,.5*(nirv(src2[receiver])+nirv(src1[receiver]))))
        values=np.column_stack((reference,plain,
                                controlled_offset(label,features[:,0],plain),
                                calibrated[1]-calibrated[0],
                                controlled_offset(label,nirv(w[1][ties])-nirv(w[0][ties]),observation2-observation1),
                                calibration_affine(label,features,model)))
        ys,xs=np.where(receiver)
        gx,gy=g1[1]*(xs+.5,ys+.5)
        bx=np.floor(gx/90).astype(np.int64)
        by=np.floor(gy/90).astype(np.int64)
        scored.append((bx*1_000_000+by, values))
    if not scored:
        return {"area":area_id,"dates":[first_day,second_day],"status":"no independently transferable common donors"}
    coords=np.concatenate([pair[0] for pair in scored])
    values=np.vstack([pair[1] for pair in scored])
    _,key=np.unique(coords,return_inverse=True)
    counts=np.bincount(key)
    qualify=counts>=6
    if not qualify.any():
        return {"area":area_id,"dates":[first_day,second_day],"status":"no valid common 90 m cell"}
    averages=np.column_stack([np.bincount(key,weights=v)[qualify]/counts[qualify] for v in values.T])
    return {"area":area_id,"dates":[first_day,second_day],"status":"ok",
            "matched_cells":int(qualify.sum()),"same_donor_locations_per_sector":32,
            "scores":{method:values_change(averages[:,i],averages[:,0]) for i,method in enumerate(METHODS,1)}}


def run():
    prior=json.loads(study.OUT.read_bytes())
    r=json.loads(INTERVALS.read_bytes())
    with study.alternate_paths():
        _,optical,alignment=route.cases()
    rows={(v["site"],v["day"]):v for v in prior["all_frozen_dates"]}
    results=[score_pair(a,d1,d2,optical,alignment["measured"],rows) for a,d1,d2 in r["disjoint_source_keys"]]
    selected=[v for v in results if v["status"]=="ok"]
    summary={name:{metric:fmean(d["scores"][name][metric] for d in selected)
                   for metric in ("mae","direction_disagreement_fraction")} for name in METHODS}
    write_json(OUT,{"scope":"retrospective product-application development; same 32 true paired Landsat pixels",
                    "source_of_frozen_data":prior["freeze_sha256"],"intervals":results,
                    "average_by_temporal_interval":summary})
    print(len(selected),sum(r["matched_cells"] for r in selected),summary,flush=True)


if __name__=="__main__":
    run()


