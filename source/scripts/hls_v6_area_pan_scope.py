"""Measure PAN correction size on all disclosed dates and issue real diagnostic maps."""

import json
from statistics import fmean, median

import numpy as np

import hls_v6_blend_area_footprint as area
import hls_v6_area_pan_common_gain as gain
import hls_v6_area_pan_sparse as pan
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import metrics, write_raster


OUT=RESULTS/"PAN_AREA_PAN_ILLUMINATION_SCOPE.json"
MAPS=RESULTS/"pan_area_illumination_examples"
ILLUSTRATION={("iowa_corn_belt","2024-07-04"),("hokkaido_tokachi","2023-06-01")}
HLS_DIFFERENCE_NOMINAL=.042
METHODS=(area.AREA_NO_WARP,gain.RAW,pan.AVERAGE)


def replay_scene(case,row,alignment,subset):
    raw,actual,grid,former,elig,real,*_=area.prepare_transfer(case,alignment["directions"])
    y,x=np.indices(grid[0])
    q=2*(y>=grid[0][0]//2)+(x>=grid[0][1]//2)
    shape=np.full((5,*grid[0]),-9999.,np.float64) if subset else None
    locks=iter(row["overlap_folds"])
    detail=[]
    input_support={}

    def additional(outputs,measurement,donors,residual,weight,group,coeff):
        old=next(locks)
        keys=(q==old["quadrant"])&real
        selected=gain.extend(outputs,measurement,donors,residual,weight,group,coeff)[gain.RAW]
        baseline=outputs[area.AREA_NO_WARP]
        guess=outputs[pan.AVERAGE]
        truth=actual[keys]
        difference=np.abs(baseline[:,1]-truth[:,1])-np.abs(selected[:,1]-truth[:,1])
        pct=float(np.mean(np.abs(selected[:,1]-baseline[:,1])/np.maximum(baseline[:,1],.02)))
        values={name:metrics(estimate,truth) for name,estimate in zip(METHODS,(baseline,selected,guess),strict=True)}
        detail.append({"quadrant":old["quadrant"],"n":len(truth),"relative_adjustment_without_receiver_labels":pct,
                       "estimated_absolute_adjustment_mean":float(np.mean(abs(selected[:,1]-baseline[:,1]))),
                       "scores":values})
        if shape is not None:
            shape[:,keys]=np.stack((raw[keys,1],baseline[:,1],selected[:,1],truth[:,1],difference))
        return {}

    def indicator(quadrant, original, corrected_nir):
        corrected = gain.preserve_ratio(original, corrected_nir)
        fraction = np.abs(corrected[:,1]-original[:,1])/np.maximum(original[:,1],.02)
        input_support[str(quadrant)] = {"n":len(fraction), "mean_relative_adjustment":float(fraction.mean())}

    pan.inspect(case,row,alignment["directions"],alignment["pan"],alignment["green"],
                additional_predictions=additional,input_support_callback=indicator)
    source={"area":row["area"],"site":row["site"],"day":row["day"],"n":sum(v["n"] for v in detail),
            "relative_discrepancy_scope_indicator":fmean(r["mean_relative_adjustment"] for r in input_support.values()),
            "reference_overlap_relative_adjustment":fmean(r["relative_adjustment_without_receiver_labels"] for r in detail),
            "input_only_receiver_support_by_quadrant":input_support,"folds":detail}
    if shape is not None:
        label=(row["area"],row["day"])
        name=f"{label[0]}_{label[1]}_nir_illumination.tif"
        source["actual_30m_geotiff"]=write_raster(MAPS/name,grid,shape,
            ("Official S30 narrow NIR","Frozen area narrow NIR","PAN common gain narrow NIR",
             "Held-out HLS L30 narrow NIR","Absolute error reduction vs area"))
    return source


def evaluate(rows):
    metrics_=("nir_mae","ndvi_mae","nirv_mae")
    consistent={kind:{} for kind in (area.AREA_NO_WARP,pan.AVERAGE)}
    for control,fields in consistent.items():
        for item in metrics_:
            d=[fmean(r["scores"][control][item]-r["scores"][gain.RAW][item] for r in scene["folds"]) for scene in rows]
            fields[item]={"point_estimate_gain":fmean(d),"median_gain":median(d),
                          "dates_positive_above_machine_tolerance":sum(a>1e-12 for a in d),
                          "minimum_leave_one_date_out_gain":min((sum(d)-z)/(len(d)-1) for z in d) if len(d)>1 else None}
    return {"dates":len(rows),"regions":{a:sum(r["area"]==a for r in rows) for a in sorted({v["area"] for v in rows})},
            "relative_effects":consistent}


def run():
    reported=[]
    for record in (pan.records_new(),pan.records_older()):
        _,cases,g,all_rows=record
        for r in all_rows:
            if not r["overlap_folds"]:
                continue
            key=r["site"],r["day"]
            tag=":".join(key)
            setup={"directions":g["measured"][tag],"pan":g["source_crops"][tag],"green":g["green"][tag]}
            reported.append(replay_scene(cases[key],r,setup,key in ILLUSTRATION))
    groups={"all":reported,
            "above_previous_hls_nominal_inter_sensor_difference":[r for r in reported if r["relative_discrepancy_scope_indicator"]>HLS_DIFFERENCE_NOMINAL],
            "inside_previous_hls_nominal_inter_sensor_difference":[r for r in reported if r["relative_discrepancy_scope_indicator"]<=HLS_DIFFERENCE_NOMINAL]}
    result={"scope":"post-unblinding grouping for desk assessment; threshold is a scale witness, not an acceptance criterion",
            "criterion":"PAN correction relative to frozen narrow NIR on S30-only receiver support; donor choice and normalization use the remote area, evaluation follows the registered quadrants",
            "prior_hls_nominal_relative_difference":HLS_DIFFERENCE_NOMINAL,
            "paper":"https://doi.org/10.1016/j.rse.2025.114723",
            "summary":{name:evaluate(v) for name,v in groups.items() if v},"rows":reported}
    write_json(OUT,result)
    print(result["summary"],flush=True)


if __name__=="__main__":
    run()
