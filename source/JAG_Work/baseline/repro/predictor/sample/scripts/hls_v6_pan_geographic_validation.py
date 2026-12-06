"""Preregister and run blind geographic validation of the PAN-aware HLS transfer."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from io import BufferedReader
import json
from statistics import fmean
from zipfile import ZipFile

import pandas as pd

import hls_v6_native_external as native
import hls_v6_paired_native_statistics as statistics
import hls_v6_transfer_acquisition_recovery as repair
from hls_v5_products import checksum
from hls_v6_direct_pan_alignment import acquire_green, original_displacement
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_archive_catalogue import SOURCE, SIZE, open_child
from hls_v6_pan_panel_screen import OUT as SCREEN
from hls_v6_pan_registration_probe import BoundedZipRanges, index_rows
from hls_v6_pan_source_headers import normalize
from hls_v6_pan_sparse_transfer import FULL_OUT, GUARDED, PROPOSED, assess
from scientific_replay import verify_source


EXT = R6/"pan_geographic_validation"
REGISTRATION = RESULTS/"PAN_GEOGRAPHIC_FREEZE.json"
PROTOCOL = RESULTS/"PAN_GEOGRAPHIC_PROTOCOL.md"
HLS_INPUTS = RESULTS/"PAN_GEOGRAPHIC_HLS_INPUTS.json"
SOURCE_REPAIR = RESULTS/"PAN_GEOGRAPHIC_SOURCE_RECOVERY.json"
PAN_INPUTS = RESULTS/"PAN_GEOGRAPHIC_PAN_INPUTS.json"
OBSERVATIONS = RESULTS/"PAN_GEOGRAPHIC_ORIGINAL_ALIGNMENTS.json"
OUT = RESULTS/"PAN_GEOGRAPHIC_RESULTS.json"
MAPS = RESULTS/"pan_geographic_product_maps"
REFERENCE = ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv"


def freeze():
    if REGISTRATION.is_file() or any(p.is_file() for p in EXT.rglob("*")):
        raise FileExistsError("The recorded geography and method may only be assigned once")
    dev = json.loads(FULL_OUT.read_bytes())["rows"]
    all_dates = [{m: fmean(z["metrics"][m]["ndvi_mae"] for z in r["folds"])
                  for m in r["folds"][0]["metrics"]} for r in dev if r.get("folds")]
    if len(all_dates)<2:
        raise ValueError("Insufficient independent dates for confirming a reproducible development effect")
    performance = {method: fmean(row[method] for row in all_dates) for method in all_dates[0]}
    selected = min((PROPOSED,GUARDED),key=performance.get)
    controls = tuple(k for k in performance if k not in {selected,"official","published_red"})
    equal_pan = tuple(k for k in controls if k not in {"unshifted_native_pooled","native_no_pan_with_validated_residual"})
    if performance[selected]>=min(performance[k] for k in (*equal_pan,"published_red")) or performance["official"]-performance[selected]<.004:
        raise ValueError("Development does not show a gain over a fair control already using the same PAN information")
    panel = json.loads(SCREEN.read_bytes())
    regions = panel["joint_eligible"]
    if min(map(len,regions.values()))<10:
        raise ValueError("Fewer than ten geometry-qualified candidate dates in a new region")
    sites, groups = defaultdict(list), {}
    for group, rows in regions.items():
        for row in rows:
            sites[row["area"]].append(row)
            groups[row["area"]] = group
    scripts = (*native.FROZEN_SCRIPTS,"hls_v6_pan_geographic_validation.py","hls_v6_pan_sparse_transfer.py",
               "hls_v6_pan_panel_screen.py","hls_v6_pan_registration_probe.py","hls_v6_direct_pan_alignment.py",
               "hls_v6_radiometric_tie_diagnostic.py","hls_v6_pan_archive_catalogue.py",
               "hls_v6_transfer_acquisition_recovery.py","hls_v6_external_geometry_screen.py","hls_v6_pan_source_headers.py")
    paths = [ROOT/"scripts"/n for n in scripts]+[SCREEN, FULL_OUT, PROTOCOL, REFERENCE]
    output = {"state":"blind_before_external_reflectance_and_registration_pixels",
              "time_utc":datetime.now(timezone.utc).isoformat(),"operation":selected,
              "sites":dict(sites),"group_by_site":groups,"centers":{s:panel["coordinates"][s] for s in sites},
              "compare_equal_information":controls,"development_mean_dates":performance,
              "development_controls_using_pan":equal_pan,
              "min_dates_per_region":5,"ndvi_gain_over_official":.004,"donor_budget":32,
              "script_and_protocol_sha256":{p.relative_to(ROOT).as_posix():checksum(p) for p in paths},
              "source_metadata_sha256":{p:h for p,h in panel["source_metadata_sha256"].items()
                                         if any(p.endswith(f"_{s}.json") for s in sites)}}
    write_json(REGISTRATION,output)
    print("frozen", selected, {s:len(v) for s,v in regions.items()},checksum(REGISTRATION),flush=True)


def locked(catalogue=True):
    freeze_values = json.loads(REGISTRATION.read_bytes())
    for key in ("script_and_protocol_sha256", "source_metadata_sha256") if catalogue else ("script_and_protocol_sha256",):
        for f,digest in freeze_values[key].items():
            verify_source(ROOT/f,digest)
    return freeze_values


@contextmanager
def reader_settings(lock):
    new = {"EXTERNAL_AREAS":tuple(lock["sites"]), "AREAS":lock["centers"], "FROZEN":REGISTRATION,
           "RECEIPTS":HLS_INPUTS,"CANDIDATE":lock["operation"],"HLS_WINDOWS":EXT/"hls",
           "SEN2COR_WINDOWS":EXT/"sen2cor","SPATIAL_WINDOWS":EXT/"spatial","quantification":repair.metadata_offset}
    old = {k:getattr(native,k) for k in new}
    original_path = repair.PATHS,repair.ANGLE_FILES
    for k,v in new.items():
        setattr(native,k,v)
    repair.PATHS,repair.ANGLE_FILES = EXT/"spatial", EXT/"hls"
    try:
        yield
    finally:
        for k,v in old.items():
            setattr(native,k,v)
        repair.PATHS,repair.ANGLE_FILES=original_path


def collect_hls():
    lock=locked()
    with reader_settings(lock):
        native.collect()
        no_grid=[r for r in json.loads(HLS_INPUTS.read_bytes())["dates"] if r["status"]=="read_error"]
        if no_grid:
            with ThreadPoolExecutor(max_workers=6) as pool:
                checks=list(pool.map(lambda r:repair.exact_usgs_geometry(r,lock["centers"][r["area"]]),no_grid))
            write_json(SOURCE_REPAIR,{"freeze_sha256":checksum(REGISTRATION),"source_checks":checks})
            if any(r["status"]=="verified_exact_source_scene" for r in checks):
                native.collect()
        normalize(HLS_INPUTS,EXT/"normalized_headers",keep_original=True)


def fetch_pan(site, day_rows):
    loaded={}
    dest=EXT/"pan"
    with BoundedZipRanges(SOURCE,"*",SIZE) as remote, ZipFile(BufferedReader(remote)) as parent:
        info=parent.getinfo(f"test_{site.upper()}.zip")
        with open_child(remote,info) as child:
            path=next(p for p in child.namelist() if p.endswith("/landsat/index_pan.csv"))
            membership=index_rows(child.read(path))
            parent_dir=path.rsplit("/",1)[0]
            for r in day_rows:
                day=r["day"]
                loaded[day]={}
                for name in ("bands","mask"):
                    source=f"{parent_dir}/{membership[day][name]}"
                    p=dest/f"{site}_{source.rsplit('/',1)[1]}"
                    if not p.is_file():
                        raw=child.read(source)
                        pending=p.with_suffix(".part")
                        pending.write_bytes(raw)
                        pending.replace(p)
                    loaded[day]["p_"+name]={"path":p.relative_to(ROOT).as_posix(),"sha256":checksum(p),
                                          "source_child_zip":info.filename,"source_member":source}
        return site,{"days":loaded,"byte_support_hashes":remote.receipts}


def collect_pan():
    lock=locked()
    (EXT/"pan").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs=[pool.submit(fetch_pan,site,rows) for site,rows in lock["sites"].items()]
        outcomes=dict(job.result() for job in jobs)
    write_json(PAN_INPUTS,{"freeze_sha256":checksum(REGISTRATION),"source":SOURCE,"raw_panchromatic_sources":outcomes})
    print("pan dates",{site:len(v["days"]) for site,v in outcomes.items()},flush=True)


def align():
    locked()
    inputs=json.loads(HLS_INPUTS.read_bytes())
    raw=json.loads(PAN_INPUTS.read_bytes())
    if not (inputs["freeze_sha256"]==raw["freeze_sha256"]==checksum(REGISTRATION)):
        raise ValueError("PAN and HLS inputs came from different registrations")
    scenes=inputs["dates"]
    green=acquire_green(scenes,EXT)
    measured, missing = {}, {}
    for r in scenes:
        if r["status"]!="ok":
            continue
        site,day=r["area"],r["day"]
        position=f"{site}:{day}"
        try:
            measured[position]=original_displacement(r,green[position],raw["raw_panchromatic_sources"][site]["days"][day])
            print(site,day,"measured",flush=True)
        except ValueError as error:
            missing[position]=str(error)
            print(site,day,"no PAN support",flush=True)
    write_json(OBSERVATIONS,{"freeze_sha256":checksum(REGISTRATION),"green_sources":green,"diagnostics":measured,"missing":missing})


def summarize(table,candidate):
    prior=statistics.CANDIDATE
    statistics.CANDIDATE=candidate
    try:
        return statistics.robust_summary(table)
    finally:
        statistics.CANDIDATE=prior


def score():
    lock=locked(False)
    method=lock["operation"]
    panels=lock["group_by_site"]
    pairs={(r["area"],r["day"]):(r["landsat"],r["sentinel"]) for rows in lock["sites"].values() for r in rows}
    inputs=json.loads(HLS_INPUTS.read_bytes())["dates"]
    if len(inputs)!=len(pairs) or {(r["area"],r["day"]) for r in inputs}!=pairs.keys():
        raise ValueError("The observations do not cover the exact fixed date panel")
    pan=json.loads(OBSERVATIONS.read_bytes())["diagnostics"]
    prior=pd.read_csv(REFERENCE)
    all_days=[]
    for r in inputs:
        a,d=r["area"],r["day"]
        found=pan.get(f"{a}:{d}")
        result={"area":panels[a],"site":a,"day":d,"acquisition":r["status"],"overlap_folds":[]}
        if r["status"]=="ok" and found:
            if (r["landsat"],r["sentinel"])!=pairs[a,d]:
                raise ValueError("Unexpected source unique acquisition identity")
            q=assess(r,found,prior,guarded=True,product_dir=MAPS,main_method=method)
            result |= {"overlap_folds":[{"quadrant":f["quadrant"],"n":f["n"],"donors":f["donor_count"],
                                        "limited_donor_scores":{"32":f["metrics"]},"calibration_strength":f["calibration_strength"]}
                                       for f in q["folds"]], "physical_conservation":q["physical_conservation"]}
            if "application_product" in q:
                result["application_product"]=q["application_product"]
        all_days.append(result)
        print(a,d,len(result["overlap_folds"]),flush=True)
    table=statistics.date_table(all_days,32)
    overall=summarize(table,method)
    cohorts={g:summarize([r for r in table if r["area"]==g],method) for g in sorted(set(panels.values()))}
    gate={"min_independent_dates":min(r["n_dates"] for r in cohorts.values())>=lock["min_dates_per_region"]}
    best=None
    if all(r["n_dates"] for r in cohorts.values()):
        scores=overall["mean_date_scores"]
        best=min(lock["compare_equal_information"],key=lambda k:scores[k]["ndvi_mae"])
        c=scores[method]
        angle=overall["contrasts_to_primary_method"][best]["ndvi_mae"]
        gate |= {"overall_gain_at_least_point004_over_official":scores["official"]["ndvi_mae"]-c["ndvi_mae"]>=.004,
                 "lower_error_than_refit_published":c["ndvi_mae"]<scores["published_red"]["ndvi_mae"],
                 "lower_error_than_strongest_same_input":angle["gain_over_control"]>0,
                 "positive_for_both_areas_against_official_and_strongest":all(
                     min(v["mean_date_scores"][k]["ndvi_mae"] for k in ("official",best))>v["mean_date_scores"][method]["ndvi_mae"]
                     for v in cohorts.values()),
                 "same_info_date_interval_wholly_positive":angle["paired_dates_preserving_areas_95pct"][0]>0,
                 "actual_threshold_area_gain_over_official":c[statistics.METRICS[-1]]<scores["official"][statistics.METRICS[-1]]}
    write_json(OUT,{"state":"passed_frozen_product_gates" if all(gate.values()) else "frozen_product_gates_incomplete",
                    "freeze_sha256":checksum(REGISTRATION),"operation":method,"strongest_same_input":best,
                    "primary_checks":gate,"paired_summary":overall,"sites":cohorts,"all_frozen_dates":all_days})
    print({g:v["n_dates"] for g,v in cohorts.items()},gate,flush=True)


if __name__=="__main__":
    actions={"freeze":freeze,"collect-pan":collect_pan,"collect-hls":collect_hls,"align":align,"score":score}
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=actions)
    actions[cli.parse_args().action]()
