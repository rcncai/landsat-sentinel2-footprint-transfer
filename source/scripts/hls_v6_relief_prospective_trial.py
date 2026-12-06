"""Freeze and execute the independent relief test with its complete comparator set."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read
from hls_v6_bioscape_terrain_transfer import OUTPUT as PILOT
from hls_v6_inputs import ROOT, write_json
import hls_v6_landsat8_c1_prospective_trial as baseline
from hls_v6_pareto_case import write_raster
import hls_v6_prospective_switch_inputs as paired_inputs
import hls_v6_relief_blind_inputs as ready
import hls_v6_relief_product_model as model
from scientific_replay import verify_source


RESULT = ready.BASE/"FIRST_INDEPENDENT_RELIEF_OUTCOME.json"
REPLAY = ready.BASE/"OPENED_SCENE_COMPATIBILITY_REPLAY.json"
METHODS = ready.BASE/"RELIEF_TEST_PROTOCOL.md"
PROTECTED = (ready.SOURCE,ready.PRE_SUN,ready.TIES_SOURCE,ready.TERRAIN,ready.PAN,ready.NATIVE,ready.MSI_READY,
             ready.SWITCH,ready.OLD_PLAN,ready.RECOVERED,PILOT,REPLAY,METHODS,ROOT/"GOAL_V6.md",ROOT/"GOAL_V6_1.md")
GATES = ("baseline_official","ndvi_gain_over_official","ndvi_noninferiority_margin","nir_date_win_fraction",
         "min_dates_per_region","desired_dates_per_region","donor_budget","maximum_gap_days_for_temporal_application",
         "pan_photometric_input_trigger")


def evidence(row):
    matches = (row["p_bands"],row["p_mask"]) if "p_bands" in row else row["layers"]
    return {r["path"]:r["sha256"] for r in matches if "sha256" in r}


def freeze():
    if any(p.exists() for p in (ready.PLAN,ready.OPTICAL,ready.GEOMETRY,ready.ENDPOINTS,ready.NUMERICAL,RESULT,ready.DATA/"hls")):
        raise FileExistsError("The first scientific declaration must precede all score-bearing data access")
    old,source,replay = (read(n) for n in (ready.OLD_PLAN,ready.SOURCE,REPLAY))
    verify_source(Path(model.__file__),replay["new_scoring_scene_model_sha256"])
    if replay["old_method_fold_comparisons"]==0 or replay["candidate_or_controls_tuned_with_new_scene"]:
        raise ValueError("Need the compatibility check on the already scored archive")
    msi = read(ready.MSI_READY)
    verify_source(ready.SOURCE,msi["source_cohort_sha256"])
    verify_source(ready.SOURCE,read(ready.SWITCH)["plan_sha256"])
    if min(msi["native_companions"].values())<old["min_dates_per_region"]:
        raise ValueError("The blind per-region minimum has not been met")
    with ready.paths():
        observed = list(ready.optical.registration_records())
    order = {a:[r for r in observed if r["area"]==a] for a in source["centers"]}
    files = dict(source["source_hashes"])
    metadata = {r["catalogue"]:r["sha256"] for r in msi["dates"] if r["status"]=="catalogue_match"}
    if len(metadata)==0 or len(observed)!=sum(msi["native_companions"].values()):
        raise ValueError("Frozen sites and exact MSI matches disagree")
    files |= metadata
    for row in msi["dates"]:
        if check := row.get("non_target_green_radiometric_check"):
            for k in ("hls_original_green","provider_boa_green"):
                r = check[k]
                files[r["path"]] = r["sha256"]
    for group,item in ((ready.PAN,"dates"),(ready.PRE_SUN,"records")):
        for row in read(group)[item]:
            files |= evidence(row)
    for r in read(ready.TERRAIN)["sources"]:
        files[r["path"]] = r["sha256"]
    for row in read(ready.TIES_SOURCE)["dates"]:
        for report in ready.old_cohort.source_receipts(row):
            files[report["path"]] = report["sha256"]
    for row in read(ready.SWITCH)["l30_only_source_records"]:
        if row["status"]=="quality_read":
            files |= evidence(row)
    for p in {*PROTECTED,*baseline.paths_of_executed_project_code(),Path(__file__).resolve(),baseline.PRIOR.scorer.route.REFERENCE}:
        files[p.relative_to(ROOT).as_posix()] = checksum(p)
    for path,digest in files.items():
        verify_source(ROOT/path,digest)
    historical = old["strongest_same_information_controls"]
    controls = sorted({old["candidate"],*historical,*model.NEW_CONTROLS})
    declared = {k:old[k] for k in GATES} | {"scope":"Independent terrain test with two untouched geographic receivers and true 90 m switch partners",
               "centers":source["centers"],"sites":order,"files_sha256":files,"freeze_utc":datetime.now(timezone.utc).isoformat(),
               "legacy_candidate":old["candidate"],"legacy_controls":historical,"candidate":model.PRIMARY,
               "strongest_same_information_controls":controls,"fixed_steep_subset_degrees":model.STEEP_DEG,
               "independent_evaluation_unit":"Equal-weighted date with 4 held-out quadrants; report fixed-region and resampled-region gains",
               "zero_score_bearing_target_rasters_at_freeze":True,"new_optical_scores_at_freeze":0}
    write_json(ready.PLAN,declared)
    print("Frozen",{a:len(rows) for a,rows in order.items()},len(controls),"controls",len(files),"source/code hashes",flush=True)


def collect():
    with ready.paths():
        ready.optical.verified_plan()
        if not ready.OPTICAL.is_file():
            ready.optical.collect()
        if not ready.ENDPOINTS.is_file():
            with patch.multiple(paired_inputs,PLAN=ready.SOURCE,OUT=ready.ENDPOINTS,DATA=ready.DATA/"switch_l30"), \
                    patch.object(paired_inputs.intervals,"OUT",ready.SWITCH):
                paired_inputs.run(False)
        if not ready.GEOMETRY.is_file():
            ready.old_geometry.run()


def subset(folds):
    eligible = [f for f in folds if f["steep_eligible_pixels"]>0]
    return [{"quadrant":f["quadrant"],"n":f["steep_eligible_pixels"],"limited_donor_scores":{"32":f["steep_scores"]}} for f in eligible]


def geotiff(a, day, slots):
    frame = slots[0][0]
    names = tuple(slots[0][2])
    layout = (*[f"{k} narrow NIR" for k in names],"L30 reference narrow NIR","GLO30 slope degrees","Physical illumination ratio")
    raster = np.full((len(layout),*frame[0]),-9999.,dtype=float)
    for _,mask,pred,target,factor,slope in slots:
        raster[:,mask] = np.stack((*[pred[k][:,1] for k in names],target[:,1],slope[mask],factor[mask]))
    return write_raster(ready.BASE/f"{a}_{day}_held_real_reflectance.tif",frame,raster,layout,"float64")


def score(write=True):
    if write and RESULT.is_file():
        raise FileExistsError("Retain the first independent trial result")
    with ready.paths():
        plan = ready.optical.verified_plan()
        a,b,c,hashes = baseline.scoring_inputs()
    files = read(ready.TERRAIN)["sources"]
    for s in files:
        verify_source(ROOT/s["path"],s["sha256"])
        hashes["files_sha256"][s["path"]] = s["sha256"]
    if ready.NUMERICAL.is_file():
        if read(ready.NUMERICAL)!=hashes:
            raise ValueError("The frozen raw score inputs differ")
    elif write:
        write_json(ready.NUMERICAL,hashes)
    else:
        raise FileNotFoundError(ready.NUMERICAL)
    qa = ready.optical.by_date(read(ready.PRE_SUN)["records"])
    surface = {r["area"]:r for r in files}
    reference = pd.read_csv(baseline.PRIOR.scorer.route.REFERENCE)
    dates,steep,flags,samples,captured = [],[],[],{},{}
    for area,rows in plan["sites"].items():
        for r in rows:
            key = area,r["day"]
            geom = b[key]
            if geom["status"]!="scored_geometry":
                flags.append({"area":area,"day":key[1],"status":geom["status"],"reason":geom.get("reason")})
                continue
            slots = [] if area not in captured else None
            date,payload = model.issue(a[key],geom,qa[key],reference,plan,surface[area],slots)
            dates.append(date)
            if payload is not None:
                samples[key] = payload
                if slots:
                    if write:
                        raster = geotiff(*key,slots)
                    else:
                        stored = next(x for x in read(RESULT)["actual_product_examples"] if x["area"]==area)
                        raster = stored["raster"]
                        verify_source(ROOT/raster["path"],raster["sha256"])
                    captured[area] = {"area":area,"day":key[1],"raster":raster}
            elif not date["overlap_folds"]:
                flags.append({"area":area,"day":key[1],"status":"no_common_held_out_target_support"})
            selected = subset(date["overlap_folds"])
            if selected:
                steep.append(date | {"overlap_folds":selected})
            print(*key,len(date["overlap_folds"]),sum(f["n"] for f in selected),flush=True)
    periods,omitted = [],[]
    for area,site in read(ready.SWITCH)["site_summary"].items():
        for interval in site["selected_nonoverlapping_intervals"]:
            anchor,partner = interval["switch_day"],interval["l30_only_day"]
            key = area,anchor
            source = c[area,partner]
            item = {"area":area,"dates":sorted((anchor,partner)),"sentinel_day":anchor}
            if key not in samples or any(r["status"]!="ok" for r in source["layers"]):
                omitted.append(item | {"reason":"Missing fixed source or qualifying optical endpoint"})
                continue
            _,_,values = baseline.new_method.change(samples[key],source,anchor,partner,plan)
            if values is None:
                omitted.append(item | {"reason":"No common qualifying 90 m real interval"})
            else:
                periods.append(item | values)
    day = baseline.PRIOR.scorer.summarize(dates,plan)
    relief = baseline.PRIOR.scorer.summarize(steep,plan)
    time = baseline.PRIOR.temporal.summary(periods,plan)
    issued = {"scope":"Frozen all-pixel and prespecified illuminated >=20 degree vegetation test, actual relative HLS consistency",
              "freeze_sha256":checksum(ready.PLAN),"numeric_inputs_sha256":checksum(ready.NUMERICAL),
              "all_same_day":day,"prespecified_steep_same_day":relief,"actual_nirv_switch":time,
              "dates":dates,"intervals":periods,"omitted_dates":flags,"omitted_intervals":omitted,"actual_product_examples":list(captured.values())}
    if write:
        write_json(RESULT,issued)
    print(day["checks"],relief["checks"],time.get("stable_mae_improvement"),flush=True)
    return issued


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    step = {"freeze":freeze,"collect":collect,"score":score}
    parser.add_argument("stage",choices=tuple(step))
    step[parser.parse_args().stage]()
