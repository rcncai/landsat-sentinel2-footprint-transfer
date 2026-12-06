"""Measure stage changes on exactly the same real NASA satellite observations."""

import json

import numpy as np
import pandas as pd

from hls_v5_bandpass import ndvi
from hls_v6_inputs import R6, RESULTS, write_json
from hls_v6_nasa_stages import COMMON, STAGES
from scientific_replay import verify_source


def basic_metrics(values):
    return {"bias": float(values.mean()), "mae": float(np.abs(values).mean()),
            "rmse": float(np.sqrt(np.mean(values**2)))}


def incremental(before, after):
    change = after-before
    total = float(np.mean(after**2)-np.mean(before**2))
    terms = {"mean_change": float(change.mean()), "mean_abs_change": float(np.abs(change).mean()),
             "mse_change": total, "co_motion": float(2*np.mean(before*change)), "new_component_power": float(np.mean(change**2))}
    np.testing.assert_allclose(total, terms["co_motion"]+terms["new_component_power"], atol=1e-15, rtol=0)
    return terms


def analyse(d):
    stage_values = {k: d[k].astype(float)*.0001 for k in d.files
                    if k.split("_")[0] in STAGES and len(k.split("_")) == 3}
    assert np.array_equal(d["TOA_tile"], d["Intermediate_tile"])
    assert np.array_equal(d["TOA_date"], d["Intermediate_date"])
    mask = d["intersect_snow"].astype(bool) & d["intersect_water"].astype(bool)
    mask &= ((d["mask_L30"] & 63) == 0)
    s_vi = ndvi(stage_values["bandpass_S30_red"], stage_values["bandpass_S30_nir"])
    mask &= (s_vi >= .45) & (s_vi <= .90)
    mask &= np.logical_and.reduce([(v > -.10) & (v <= 1) for v in stage_values.values()])
    pairs = sorted(set(zip(d["tile_code"],d["TOA_date"])))
    residual = {}
    for p in STAGES:
        for b in COMMON:
            residual[p,b] = stage_values[f"{p}_S30_{b}"]-stage_values[f"{p}_L30_{b}"]
        residual[p,"ndvi"] = (ndvi(stage_values[f"{p}_S30_red"],stage_values[f"{p}_S30_nir"])
                                -ndvi(stage_values[f"{p}_L30_red"],stage_values[f"{p}_L30_nir"]))
    groups = []
    flat_rows = []
    terms = [*COMMON, "ndvi"]
    for tile, date in pairs:
        keep = mask & (d["tile_code"]==tile) & (d["TOA_date"]==date)
        count = int(keep.sum())
        if count < 100:
            groups.append({"tile": str(tile), "date_yyyyddd":int(date), "status":"insufficient_vegetation", "native_pairs": count})
            continue
        stages = {stage: {key: basic_metrics(residual[stage,key][keep]) for key in terms} for stage in STAGES}
        stages_change = {}
        for before, after in zip(list(STAGES)[:-1], list(STAGES)[1:], strict=True):
            name = f"{before}_to_{after}"
            stages_change[name] = {key: incremental(residual[before,key][keep], residual[after,key][keep]) for key in terms}
            stages_change[name]["sensor_red_change"] = {
                sensor: float(np.mean((stage_values[f"{after}_{sensor}_red"]-stage_values[f"{before}_{sensor}_red"])[keep]))
                for sensor in ("L30","S30")}
        r = ndvi(stage_values["bandpass_L30_red"][keep],stage_values["bandpass_S30_nir"][keep])
        n = ndvi(stage_values["bandpass_S30_red"][keep],stage_values["bandpass_L30_nir"][keep])
        truth = ndvi(stage_values["bandpass_L30_red"][keep],stage_values["bandpass_L30_nir"][keep])
        oracle = {"reference_red_only": basic_metrics(r-truth), "reference_nir_only": basic_metrics(n-truth)}
        groups.append({"tile": str(tile), "date_yyyyddd":int(date), "status":"scored", "native_pairs": count,
                       "by_stage": stages, "stage_increment": stages_change, "reflectance_interventions": oracle})
        for step, results in stages.items():
            for band, row in results.items():
                flat_rows.append({"tile":str(tile),"date":int(date),"paired_n":count,"stage":step,"band":band,**row})
    scored = [g for g in groups if g["status"]=="scored"]
    averages = {
        stage: {band: {metric: float(np.mean([g["by_stage"][stage][band][metric] for g in scored]))
                      for metric in ("bias","mae","rmse")} for band in terms}
        for stage in STAGES
    } if scored else {}
    interventions = {method: float(np.mean([g["reflectance_interventions"][method]["mae"] for g in scored]))
                     for method in ("reference_red_only","reference_nir_only")} if scored else {}
    return {"raw_rows": len(mask), "scored_tile_dates": len(scored), "equal_tile_date_stage_scores": averages,
            "equal_tile_date_final_intervention":interventions,"tile_dates":groups}, flat_rows


def main():
    r = json.loads((R6 / "nasa_processing_stage_receipt.json").read_bytes())
    path = R6 / r["path"]
    verify_source(path, r["sha256"])
    with np.load(path, allow_pickle=False) as data:
        summary, rows = analyse(data)
    if not summary["scored_tile_dates"]:
        raise ValueError("No qualifying stage comparison from the fixed NASA positions")
    write_json(RESULTS / "nasa_real_stage_decomposition.json", summary)
    pd.DataFrame(rows).to_csv(RESULTS / "nasa_real_stage_tile_dates.csv", index=False, float_format="%.10g", lineterminator="\n")
    for name, stage in summary["equal_tile_date_stage_scores"].items():
        print(name, {band:round(score["mae"], 6) for band,score in stage.items()})
    print(summary["scored_tile_dates"], "independent tile-date units",summary["equal_tile_date_final_intervention"])


if __name__ == "__main__":
    main()
