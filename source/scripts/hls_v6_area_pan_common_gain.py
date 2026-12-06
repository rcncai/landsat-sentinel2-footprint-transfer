"""Keep the measured red/NIR ratio under a shared PAN-driven illumination correction."""

import json
from statistics import median
from unittest.mock import patch

import numpy as np

import hls_v6_blend_area_footprint as area
import hls_v6_area_pan_sparse as pan
import hls_v6_paired_native_statistics as stats
from hls_v5_bandpass import ndvi
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC
from hls_v6_pareto_statistics import table


OUT=RESULTS/"PAN_AREA_PAN_COMMON_GAIN.json"
RAW="pan_common_relative_illumination"
ROBUST="pan_common_illumination_with_tie_uncertainty"
CHECKED="pan_common_illumination_with_donor_check"
VISIBLE="ordinary_visible_pan_common_gain"
CANDIDATES=(RAW,ROBUST,CHECKED,VISIBLE)


def preserve_ratio(before, target_nir):
    factor=target_nir/before[:,1]
    limits=np.maximum(before[:,0],before[:,1])
    factor=np.minimum(factor,1./limits)
    after=before*factor[:,None]
    np.testing.assert_allclose(ndvi(*before.T),ndvi(*after.T),rtol=0,atol=2e-12)
    return after


def slope_lower_bound(shape, feature, residual, ties, membership):
    if shape is None:
        return None
    samples=[]
    for j in range(4):
        active=membership!=j
        selection=pan.fit_shape(feature[active],residual[active],ties[active],relative=False)
        if selection is not None:
            samples.append(selection[1])
    if len(samples)!=4:
        return None
    standard_error=np.std(samples,ddof=0)*np.sqrt(3.)
    coeff=list(shape)
    coeff[1]=max(float(coeff[1]-standard_error),0.)
    return coeff


def extend(outputs, illumination, sources, target_residual, donor_weights, holdout, shape):
    ordinary=outputs[area.AREA_NO_WARP]
    floor=slope_lower_bound(shape,sources,target_residual,donor_weights,holdout)
    value=np.clip(ordinary[:,1]+pan.adjustment(illumination,floor),.00005,1.)
    return {RAW:preserve_ratio(ordinary,outputs[pan.PHYSICAL][:,1]),ROBUST:preserve_ratio(ordinary,value),
            CHECKED:preserve_ratio(ordinary,outputs[pan.CROSS_VALIDATED][:,1]),
            VISIBLE:preserve_ratio(ordinary,outputs[pan.VISIBLE][:,1])}


def describe(rows,responses):
    daily=[]
    for item in rows:
        for key in responses:
            scores=[x["limited_donor_scores"]["32"] for x in item["overlap_folds"]]
            reference=area.AREA_NO_WARP
            improvements={m:float(np.mean([score[reference][m]-score[key][m] for score in scores]))
                          for m in ("ndvi_mae","nir_mae","red_mae",NIRV_STATISTIC)}
            daily.append({"site":item["site"],"day":item["day"],"area":item["area"],"candidate":key,
                          "mean_improvement":improvements})
    return daily


def run():
    work={"tokachi_sacramento":pan.records_new(),"iowa_lublin":pan.records_older()}
    known={}
    all_rows=[]
    for name,(freeze,images,geometry,rows) in work.items():
        prepared=[]
        for row in rows:
            if not row["overlap_folds"]:
                continue
            key=(row["site"],row["day"])
            t=":".join(key)
            item=pan.inspect(images[key],row,geometry["measured"][t],geometry["source_crops"][t],
                             geometry["green"][t],additional_predictions=extend)
            prepared.append(item)
            print(name,key,flush=True)
        all_rows.extend(prepared)
        known[name]={"base_freeze":freeze,"rows":prepared}
    performance={}
    for panel,rows in [("all",all_rows),*[(k,v["rows"]) for k,v in known.items()]]:
        summary={}
        for name in CANDIDATES:
            with patch.multiple(stats,CANDIDATE=name,METRICS=stats.METRICS+(NIRV_STATISTIC,)):
                summary[name]=stats.robust_summary(table(rows))
        performance[panel]=summary
    per_date=describe(all_rows,CANDIDATES)
    write_json(OUT,{"scope":"disclosed scenes only; current method scaled using original 32 donor labels",
                    "panels":known,"results":performance,"per_date":per_date})
    for name, d in performance["all"].items():
        comparators=(area.AREA_NO_WARP,area.AREA_MEASURED,pan.AVERAGE)
        print(name,{k:{m:(v["gain_over_control"],v["n_dates_won"],v["average_by_area"])
                       for m,v in d["contrasts_to_primary_method"][k].items()
                       if m in ("ndvi_mae","nir_mae","nirv_mae")} for k in comparators},flush=True)


if __name__=="__main__":
    run()
