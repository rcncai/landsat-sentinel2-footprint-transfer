"""Independently aggregate the prespecified sparse native-support comparisons."""

import argparse
from collections import defaultdict
from statistics import fmean
import json

import numpy as np

from hls_v6_inputs import RESULTS,write_json


CANDIDATE = "native_support_prior_then_same_ridge"
DRAWS = 20_000
METRICS = ("ndvi_mae","red_mae","nir_mae","ndvi_above_point6_area_error_percentage_points")


def date_table(rows,budget):
    out=[]
    for row in rows:
        squares=[f["limited_donor_scores"][str(budget)] for f in row["overlap_folds"]
                 if str(budget) in f.get("limited_donor_scores",{})]
        if not squares:
            continue
        scores={name:{metric:fmean(part[name][metric] for part in squares) for metric in METRICS}
                for name in squares[0]}
        out.append({"area":row["area"],"day":row["day"],"n_quadrants":len(squares),"scores":scores})
    if len(out)!=len({(r["area"],r["day"]) for r in out}):
        raise ValueError("Dates must be unique within an area")
    return out


def robust_summary(table):
    if not table:
        return {"n_dates":0}
    groups=defaultdict(list)
    for row in table:
        groups[row["area"]].append(row)
    rng = np.random.default_rng(6413)
    mean = {name:{metric:fmean(r["scores"][name][metric] for r in table) for metric in METRICS}
            for name in table[0]["scores"]}
    comparison={}
    for control in mean:
        if control==CANDIDATE:
            continue
        outcome={}
        for metric in METRICS:
            effects={area:np.array([r["scores"][control][metric]-r["scores"][CANDIDATE][metric] for r in v])
                     for area,v in groups.items()}
            bootstrap=[]
            for d in effects.values():
                sample=rng.integers(0,len(d),size=(DRAWS,len(d)))
                bootstrap.append(d[sample].mean(axis=1))
            site_draws=np.stack(bootstrap,axis=1)
            fixed_area_replications=site_draws @ np.array([len(d)/len(table) for d in effects.values()])
            sample_regions=rng.integers(0,len(effects),size=(DRAWS,len(effects)))
            region_draws=np.take_along_axis(site_draws,sample_regions,axis=1).mean(axis=1)
            outcome[metric]={
                "gain_over_control":mean[control][metric]-mean[CANDIDATE][metric],
                "n_dates_won":int(sum(np.count_nonzero(d>0) for d in effects.values())),
                "average_by_area":{a:float(np.mean(d)) for a,d in effects.items()},
                "paired_dates_preserving_areas_95pct":np.quantile(fixed_area_replications,[.025,.975]).tolist(),
                "paired_equal_resampled_areas_and_dates_95pct":np.quantile(region_draws,[.025,.975]).tolist(),
            }
        comparison[control]=outcome
    return {"n_dates":len(table),"n_by_area":{a:len(d) for a,d in groups.items()},
            "mean_date_scores":mean,"contrasts_to_primary_method":comparison}


def dev():
    p=RESULTS/"actual_joint_native_support_expanded.json"
    source=json.loads(p.read_bytes())
    table=date_table(source["dates"],32)
    summary=robust_summary(table)
    for name,data in source["average_limited_donors"]["32"].items():
        if abs(summary["mean_date_scores"][name]["ndvi_mae"]-data["ndvi_mae"])>1e-12:
            raise ValueError("Independent date-weighted estimate differs from main replay")
    write_json(RESULTS/"independent_native_development_statistics.json",
               {"donor_limit":32,"scope":"development geography","paired_summary":summary,"dates":table})
    for control,data in summary["contrasts_to_primary_method"].items():
        r=data["ndvi_mae"]
        print(control,summary["mean_date_scores"][control]["ndvi_mae"],r["gain_over_control"],
              r["paired_dates_preserving_areas_95pct"],r["n_dates_won"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    dev()
