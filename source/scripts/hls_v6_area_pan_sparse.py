"""Calibrate the measured PAN radiometric cue using only the original 32 ties."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_external as study
import hls_v6_blend_area_footprint as area
import hls_v6_blend_external as route
import hls_v6_blend_product as method
import hls_v6_paired_native_statistics as stats
from hls_v6_area_pan_radiometry import apply_radiometry, synchronized_pan
from hls_v6_area_radiometric_headroom import optical_fold
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table


OUT=RESULTS/"PAN_AREA_PAN_SPARSE_CALIBRATION.json"
AVERAGE="plain_average_of_existing_area_candidates"
VISIBLE="sparse_visible_pan_residual"
PHYSICAL="nonnegative_pan_relative_illumination"
CROSS_VALIDATED="donor_validated_pan_relative_illumination"
CANDIDATES=(VISIBLE,PHYSICAL,CROSS_VALIDATED)
MIN_FINITE_TIES=18


def crossfitted_anchors(fields, reference, ties, reliability):
    labels=reference[ties]
    fitted=np.empty_like(labels)
    membership=np.arange(len(labels))%4
    for fold in range(4):
        ok=membership!=fold
        remote=tuple(a[ok] for a in ties)
        targets=tuple(a[~ok] for a in ties)
        _,record=optical_fold(*fields,reference,remote,targets,reliability[ok])
        fitted[~ok]=record
    return labels[:,1]-fitted[:,1],membership


def fit_shape(signal, reference, reliability, *, relative):
    good=np.isfinite(signal+reference+reliability)
    n=int(good.sum())
    if n<MIN_FINITE_TIES:
        return None
    x,y=signal[good],reference[good]
    center=np.median(x)
    data=np.column_stack((np.ones(len(x)),x-center))
    residual=y-np.median(y)
    statistic = None
    for _ in range(4):
        w=np.sqrt(reliability[good]*np.minimum(1,.020/np.maximum(abs(residual),1e-8)))
        a,b=np.linalg.lstsq(data*w[:,None],y*w,rcond=None)[0]
        if relative:
            b=max(float(b),0.)
            a=np.average(y-b*(x-center),weights=w*w)
        statistic=(float(a),float(b),float(center),float(x.min()),float(x.max()),n)
        residual=y-(a+b*(x-center))
    return statistic


def adjustment(value, shape):
    if shape is None:
        return np.zeros(value.shape)
    _,b,center,low,high,_=shape
    return np.where(np.isfinite(value),b*(np.clip(value,low,high)-center),0.)


def measured_transfer(evidence, residual, weights, membership):
    scores=[]
    for fold in range(4):
        train=membership!=fold
        verify=(~train)&np.isfinite(evidence)
        if verify.sum()<3:
            continue
        fitted=fit_shape(evidence[train],residual[train],weights[train],relative=True)
        original=residual[verify]
        adjusted=original-adjustment(evidence[verify],fitted)
        scores.append(float(np.mean(abs(original))-np.mean(abs(adjusted))))
    gate=len(scores)==4 and fmean(scores)>np.std(scores,ddof=1)/np.sqrt(len(scores))
    return bool(gate),scores


def inspect(case, archive, alignment, pan, green, *, additional_predictions=None,
            radiometry=apply_radiometry, input_support_callback=None):
    raw, reference, grid, former, eligible, real, frames, atm, first, _, alternative = area.prepare_transfer(case,alignment)
    measured,visible = synchronized_pan(case,grid,pan,green,alignment)
    rr,cc=np.indices(grid[0])
    quadrants=2*(rr>=grid[0][0]//2)+(cc>=grid[0][1]//2)
    records=[]
    for old in archive["overlap_folds"]:
        segment=old["quadrant"]
        own=quadrants==segment
        receiving=real&own
        other=real&(ndimage.distance_transform_edt(~own,sampling=30.)>=600.)
        places=method.thin(other,8)
        sel=method.space_filling_indices(places,32)
        ties=tuple(v[sel] for v in places)
        labels=reference[ties]
        weights=1./(1.+(((former[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        _,_,coarse,alt=frames[segment//2]
        new_fields=((first,atm),(coarse,alt))
        fits,original=optical_fold(*new_fields,reference,ties,receiving,weights)
        warped,direct=alternative[segment//2]
        second=method.predict(method.fit(direct,alt,ties,receiving,labels,weights),
                              method.fit(warped,alt,ties,receiving,labels,weights),fits[1])
        reference_receiver=reference[receiving]
        outputs={area.AREA_NO_WARP:original,area.AREA_MEASURED:second,AVERAGE:.5*(original+second)}
        for k in (area.AREA_NO_WARP,area.AREA_MEASURED):
            study.recompare(metrics(outputs[k],reference_receiver),old["limited_donor_scores"]["32"][k])
        difference,rel=radiometry(measured,visible[segment//2],other,first[...,1])
        residual,membership=crossfitted_anchors(new_fields,reference,ties,weights)
        coeff=fit_shape(difference[ties],residual,weights,relative=False)
        light=fit_shape(rel[ties],residual,weights,relative=True)
        enabled,by_fold=measured_transfer(rel[ties],residual,weights,membership)
        d=adjustment(rel[receiving],light)
        for name,bias in ((VISIBLE,adjustment(difference[receiving],coeff)),(PHYSICAL,d),
                          (CROSS_VALIDATED,d if enabled else np.zeros(len(original)))):
            outputs[name]=np.column_stack((original[:,0],np.clip(original[:,1]+bias,.00005,1.)))
        if additional_predictions is not None:
            options=additional_predictions(outputs, rel[receiving], rel[ties], residual, weights, membership, light)
            outputs.update(options)
        if input_support_callback is not None:
            delivery = eligible & own
            for field, contrast in new_fields:
                delivery &= np.isfinite(field).all(axis=-1) & np.isfinite(contrast).all(axis=-1)
            _, issued = optical_fold(*new_fields,reference,ties,delivery,weights)
            np.testing.assert_allclose(issued[receiving[delivery]],original,rtol=0,atol=1e-12)
            proposed = np.clip(issued[:,1]+adjustment(rel[delivery],light),.00005,1.)
            input_support_callback(segment,issued,proposed)
        measures={name:metrics(v,reference_receiver) for name,v in outputs.items()}
        records.append({"quadrant":segment,"n":len(reference_receiver),"limited_donor_scores":{"32":measures},
                        "fitted_additive_visible_cue":coeff,"fitted_relative_illumination_cue":light,
                        "positive_coefficient_validated_in_donor_groups":enabled,
                        "difference_in_nir_mae_inside_held_donor_folds":by_fold,
                        "finite_pan_receiver_pixels":int(np.isfinite(rel[receiving]).sum())})
    return {"site":archive["site"],"area":archive["area"],"day":archive["day"],"overlap_folds":records}


def records_new():
    with study.alternate_paths():
        _,cases,geom=route.cases()
    scores=json.loads(study.OUT.read_bytes())
    return scores["freeze_sha256"], cases,geom,scores["all_frozen_dates"]


def records_older():
    _,cases,geom=route.cases()
    scores=json.loads(route.OUT.read_bytes())
    enriched=json.loads(area.OUT.read_bytes())
    indexed={(r["site"],r["day"]):r for r in enriched["rows"]}
    rows=[r|{"overlap_folds":indexed[r["site"],r["day"]]["overlap_folds"]}
          for r in scores["all_frozen_dates"] if r["overlap_folds"]]
    return scores["freeze_sha256"],cases,geom,rows


def run():
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--include-earlier",action="store_true")
    opt=cli.parse_args()
    panels={"tokachi_sacramento":records_new()}
    if opt.include_earlier:
        panels["iowa_lublin"]=records_older()
    results={}
    combined=[]
    for title,(freeze,catalogue,geometry,active) in panels.items():
        fitted=[]
        for row in active:
            if not row["overlap_folds"]:
                continue
            key=row["site"],row["day"]
            token=":".join(key)
            fitted.append(inspect(catalogue[key],row,geometry["measured"][token],
                                  geometry["source_crops"][token],geometry["green"][token]))
            print(title,key,flush=True)
        combined.extend(fitted)
        results[title]={"source_freeze":freeze,"rows":fitted}
    comparisons={}
    for title,rows in [(name,d["rows"]) for name,d in results.items()]+[("combined",combined)]:
        dates=table(rows)
        comparisons[title]={}
        for name in CANDIDATES:
            with patch.multiple(stats,CANDIDATE=name,METRICS=stats.METRICS+(NIRV_STATISTIC,)):
                comparisons[title][name]=stats.robust_summary(dates)
        for name,obj in comparisons[title].items():
            effect=obj["contrasts_to_primary_method"]
            print(title,name,{k:{m:(y["gain_over_control"],y["n_dates_won"]) for m,y in effect[k].items()
                                 if m in ("ndvi_mae","nir_mae","nirv_mae")}
                             for k in (area.AREA_NO_WARP,area.AREA_MEASURED,AVERAGE)},flush=True)
    write_json(OUT,{"scope":"result uses only frozen 32 ties, panels reopened after prior assessment",
                    "outcomes":comparisons,"sources":results})


if __name__=="__main__":
    run()



