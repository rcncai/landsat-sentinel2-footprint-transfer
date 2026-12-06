"""Separate coarse PAN illumination and spatial registration sensitivity."""

import argparse
import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_blend_area_footprint as area
import hls_v6_area_pan_common_gain as common
import hls_v6_area_pan_sparse as sparse
import hls_v6_paired_native_statistics as stats
from hls_v6_area_pan_radiometry import apply_radiometry
from hls_v6_inputs import RESULTS,write_json
from hls_v6_pareto_case import NIRV_STATISTIC
from hls_v6_pareto_statistics import table


OUT=RESULTS/"PAN_AREA_PAN_SEPARATE_GEOMETRY.json"
RAW_CONTROL="unsmoothed_common_illumination"
SMOOTH="coherent_150m_pan_common_illumination"
EDGES="pan_illumination_projected_away_from_translation_gradients"


def as_relative(difference,expected,target):
    return target*np.divide(difference,expected,out=np.full(expected.shape,np.nan),where=expected>.02)


def spatial(observed, expected, donors, reference):
    difference,_=apply_radiometry(observed,expected,donors,reference)
    support=np.isfinite(difference)
    density=ndimage.uniform_filter(support.astype(float),size=5,mode="constant")
    signal=ndimage.uniform_filter(np.where(support,difference,0.),size=5,mode="constant")
    available=density>=.8
    common=np.divide(signal,density,out=np.full(signal.shape,np.nan),where=available)
    return common,as_relative(common,expected,reference)


def absence_of_ground_edges(observed,expected,donors,reference):
    difference,_=apply_radiometry(observed,expected,donors,reference)
    by_y,by_x=np.gradient(expected,30.,30.)
    always=np.isfinite(difference+by_y+by_x)
    useful=donors&always
    if useful.sum()<50:
        return difference,as_relative(difference,expected,reference)
    x=np.column_stack((np.ones(useful.sum()),by_x[useful],by_y[useful]))
    value=difference[useful]
    w=np.ones(len(value))
    for _ in range(4):
        beta=np.linalg.lstsq(x*w[:,None],value*w,rcond=None)[0]
        # Corrections beyond the established subpixel support are not transferable.
        beta[1:]=np.clip(beta[1:],-15.,15.)
        e=value-x@beta
        scale=max(.0001,np.median(abs(e-np.median(e))))
        w=np.sqrt(np.minimum(1.,2.5*scale/np.maximum(abs(e),1e-9)))
    uncorrelated=np.where(always,difference-beta[1]*by_x-beta[2]*by_y,difference)
    return uncorrelated,as_relative(uncorrelated,expected,reference)


def body(panels):
    raw=json.loads(common.OUT.read_bytes())
    evidence={}
    fitted=[]
    contrasts={}
    for title,(freeze,cases,geometry,rows) in panels.items():
        recorded={(r["area"],r["day"]):r for r in raw["panels"][title]["rows"]}
        subset=[]
        for row in rows:
            if not row["overlap_folds"]:
                continue
            key=(row["site"],row["day"])
            t=":".join(key)
            calc=sparse.inspect(cases[key],row,geometry["measured"][t],geometry["source_crops"][t],
                                geometry["green"][t],additional_predictions=common.extend,radiometry=spatial)
            clean=sparse.inspect(cases[key],row,geometry["measured"][t],geometry["source_crops"][t],
                                 geometry["green"][t],additional_predictions=common.extend,radiometry=absence_of_ground_edges)
            old=recorded[row["area"],row["day"]]
            folds=[]
            for before,smooth,edge in zip(old["overlap_folds"],calc["overlap_folds"],clean["overlap_folds"],strict=True):
                if len({r["n"] for r in (before,smooth,edge)})!=1:
                    raise ValueError("A method changed the official valid receivers")
                base=before["limited_donor_scores"]["32"]
                rule={k:base[k] for k in (area.AREA_NO_WARP,area.AREA_MEASURED,sparse.AVERAGE)}
                rule|={RAW_CONTROL:base[common.RAW],
                       SMOOTH:smooth["limited_donor_scores"]["32"][common.RAW],
                       EDGES:edge["limited_donor_scores"]["32"][common.RAW]}
                folds.append({"n":before["n"],"quadrant":before["quadrant"],"limited_donor_scores":{"32":rule},
                              "matched_model_coefficients":{SMOOTH:smooth["fitted_relative_illumination_cue"],
                                                            EDGES:edge["fitted_relative_illumination_cue"]}})
            subset.append({"area":row["area"],"day":row["day"],"site":row["site"],"overlap_folds":folds})
            print(title,key,flush=True)
        fitted+=subset
        evidence[title]={"freeze_of_reused_cases":freeze,"date_rows":subset}
    for title,rows in [("all",fitted),*[(label,d["date_rows"]) for label,d in evidence.items()]]:
        result={}
        for method in (SMOOTH,EDGES):
            with patch.multiple(stats,CANDIDATE=method,METRICS=stats.METRICS+(NIRV_STATISTIC,)):
                result[method]=stats.robust_summary(table(rows))
        contrasts[title]=result
    return {"scope":"post-unblinding physically matched response comparison using only 32 true anchors",
            "registered_source_panels":evidence,"paired":contrasts}


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--include-earlier",action="store_true")
    opt=cli.parse_args()
    cohorts={"tokachi_sacramento":sparse.records_new()}
    if opt.include_earlier:
        cohorts["iowa_lublin"]=sparse.records_older()
    outcome=body(cohorts)
    write_json(OUT,outcome)
    for name,obj in outcome["paired"]["all"].items():
        c=obj["contrasts_to_primary_method"]
        print(name,{k:{m:(u["gain_over_control"],u["n_dates_won"],u["average_by_area"])
                          for m,u in c[k].items() if m in ("nir_mae","nirv_mae")}
                    for k in (area.AREA_NO_WARP,sparse.AVERAGE,RAW_CONTROL)},flush=True)


if __name__=="__main__":
    run()
