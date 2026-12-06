"""Freeze and score independent HLS native-support geographic experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import date,datetime,timezone
import json

import pandas as pd
import rasterio
import requests

from hls_v5_products import AREAS,LAYERS,checksum,credentials,crop
from hls_v6_atmosphere import CODES,find_original,path_for,quantification,signed,tile,tokens
from hls_v6_inputs import ADDITIONAL,R6,RESULTS,ROOT,available_pairs,timestamp_id,write_json
from hls_v6_joint_sampling import original_grid,score_case
from hls_v6_paired_native_statistics import CANDIDATE,date_table,robust_summary
from hls_v6_spatial_response import cut_sentinel
from scientific_replay import verify_source


EXTERNAL_AREAS=("waikato","kiboko")
PROTOCOL=RESULTS/"NATIVE_EXTERNAL_PROTOCOL.md"
FROZEN=RESULTS/"NATIVE_EXTERNAL_FREEZE.json"
RECEIPTS=RESULTS/"NATIVE_EXTERNAL_INPUT_RECEIPTS.json"
EXT=R6/"verified_external_native"
HLS_WINDOWS=EXT/"hls"
SEN2COR_WINDOWS=EXT/"sen2cor"
SPATIAL_WINDOWS=EXT/"spatial"
EXPORT=RESULTS/"external_native_product_maps"
COMPARATORS=("ordinary_low_sample_offset","ordinary_offset_on_native_support","support_prior_with_reliability_weighted_offsets",
             "ordinary_ridge","ordinary_ridge_same_native_info","ordinary_learned_native_grid_scaling","ordinary_kernel_same_native_info")
FROZEN_SCRIPTS=("hls_v6_native_external.py","hls_v6_joint_sampling.py","hls_v6_sparse_support.py","hls_v6_atmosphere.py",
                "hls_v6_multiband.py","hls_v6_spatial_response.py","hls_v6_spectral_shape.py","hls_v5_observable_test.py",
                "hls_v5_bandpass.py","hls_v6_paired_native_statistics.py","hls_v6_inputs.py","hls_v5_products.py",
                "hls_v6_overlap_transfer.py")


def freeze():
    if FROZEN.is_file():
        raise FileExistsError("This identical research version already has a registered geographic freeze")
    verified=json.loads((RESULTS/"independent_native_development_statistics.json").read_bytes())["paired_summary"]
    result=verified["mean_date_scores"]
    v=result[CANDIDATE]["ndvi_mae"]
    if result["official"]["ndvi_mae"]-v<.004 or v>=min(result[x]["ndvi_mae"] for x in (*COMPARATORS,"published_red")):
        raise ValueError("Candidate did not clear the original development gate on current baselines")
    if EXT.exists() and any(p.is_file() for p in EXT.rglob("*")):
        raise ValueError("Geographic raw folders must be unopened at initial freeze")
    selections={}
    candidates={}
    catalogue_hashes={}
    for region in EXTERNAL_AREAS:
        metadata=R6/f"stac_external_metadata_{region}.json"
        all_items=json.loads(metadata.read_bytes())
        catalogue_hashes[metadata.relative_to(ROOT).as_posix()]=checksum(metadata)
        cases=available_pairs(all_items,region,location=AREAS[region])
        candidates[region]=len(cases)
        ranked=sorted(cases.values(),key=lambda x:x[0])
        seasons=set()
        picked=[]
        for initial in (True,False):
            for _,(day,gap,l,s) in ranked:
                if len(picked)>=16 or day in [p["day"] for p in picked]:
                    continue
                d=date.fromisoformat(day)
                block=d.year,(d.month-1)//3
                if initial and block in seasons:
                    continue
                if any(abs((d-date.fromisoformat(q["day"])).days)<7 for q in picked):
                    continue
                picked.append({"area":region,"day":day,"nominated_gap_minutes":gap,"landsat":l["id"],
                               "sentinel":s["id"],"landsat_platform":l["properties"]["platform"],
                               "sentinel_platform":s["properties"]["platform"],
                               "true_granule_gap_minutes":abs((timestamp_id(l)-timestamp_id(s)).total_seconds())/60,
                               "original_catalog_cloud_cover":[l["properties"]["eo:cloud_cover"],s["properties"]["eo:cloud_cover"]]})
                seasons.add(block)
        if len(picked)<9:
            raise ValueError(f"Too few metadata-qualified independent dates at {region}")
        selections[region]=sorted(picked,key=lambda p:p["day"])
    freeze_paths=[ROOT/"scripts"/n for n in FROZEN_SCRIPTS]
    freeze_paths += [PROTOCOL,ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv"]
    content={"state":"frozen_before_opening_pixels","time_utc":datetime.now(timezone.utc).isoformat(),
             "operation":CANDIDATE,"donors_per_quadrant":32,"threshold_ndvi_official":.004,
             "same_information_baselines":COMPARATORS,"minimum_external_days_each":5,"candidate_counts":candidates,
             "script_and_protocol_sha256":{p.relative_to(ROOT).as_posix():checksum(p) for p in freeze_paths},
             "source_metadata_sha256":catalogue_hashes,"sites":selections}
    write_json(FROZEN,content)
    print("Frozen geographic dates",{key:len(x) for key,x in selections.items()},checksum(FROZEN),flush=True)


def locked(check_catalogues=True):
    if not FROZEN.is_file():
        raise FileNotFoundError("Formal registration must precede any geographic product reads")
    content=json.loads(FROZEN.read_bytes())
    for p,digest in content["script_and_protocol_sha256"].items():
        verify_source(ROOT/p,digest)
    if check_catalogues:
        for p,digest in content["source_metadata_sha256"].items():
            verify_source(ROOT/p,digest)
    assert tuple(content["sites"])==EXTERNAL_AREAS and content["operation"]==CANDIDATE
    return content


def collect():
    content=locked()
    cases=[p for area in EXTERNAL_AREAS for p in content["sites"][area]]
    paths=[HLS_WINDOWS,SEN2COR_WINDOWS,SPATIAL_WINDOWS]
    for dest in paths:
        dest.mkdir(parents=True,exist_ok=True)
    original_catalogue={item["id"]:item for path in content["source_metadata_sha256"]
                        for item in json.loads((ROOT/path).read_bytes())["records"]}
    hls_tokens=credentials([(s["day"],s["nominated_gap_minutes"],original_catalogue[s["landsat"]],
                             original_catalogue[s["sentinel"]]) for s in cases])
    with ThreadPoolExecutor(max_workers=7) as pool:
        original_msi=list(pool.map(lambda p:find_original(p,center=AREAS[p["area"]],directory=SEN2COR_WINDOWS),cases))
    s2_tokens=tokens([item for item in original_msi if item is not None])

    def total_capture(scene,item):
        area,day=scene["area"],scene["day"]
        if item is None:
            return scene|{"status":"no_exact_original_sentinel"}
        loc=AREAS[area]
        hls=[]
        for side,ref in (("l",scene["landsat"]),("s",scene["sentinel"])):
            for b in (*LAYERS[side],*ADDITIONAL[side]):
                hls.append(crop(area,day,side,b,original_catalogue[ref],hls_tokens,destination=HLS_WINDOWS,
                                center=loc,path_root=ROOT))
        loaded=scene|{"layers":hls}
        if any(b["status"]!="ok" for b in hls):
            return loaded|{"status":"incomplete_hls_windows"}
        reference=next(x["path"] for x in hls if x["side"]=="s" and x["band"]=="B04")
        with rasterio.open(ROOT/reference) as q:
            grid=q.shape,q.transform,q.crs
        filename=path_for(scene,"metadata.xml",SEN2COR_WINDOWS)
        address=item["assets"]["product-metadata"]["href"]
        if not filename.is_file():
            with requests.get(signed(address,s2_tokens),timeout=(10,24),stream=True) as r:
                r.raise_for_status()
                data=r.raw.read(2_000_001)
            if len(data)>2_000_000:
                raise ValueError("Oversized native metadata")
            filename.write_bytes(data)
        measured_scale=quantification(filename)
        alternative_layers=[tile(path_for(scene,name+".tif",SEN2COR_WINDOWS),item["assets"][name]["href"],name,
                                 grid,s2_tokens,measured_scale) for name in CODES]
        alternate={"area":area,"day":day,"alt_sentinel":item["id"],"metadata_source":address,
                   "metadata":filename.relative_to(ROOT).as_posix(),"xml_sha256":checksum(filename),
                   "native_scale":measured_scale,"layers":alternative_layers}
        if any(v["status"]!="ok" for v in alternative_layers):
            return loaded|{"alternate":alternate,"status":"incomplete_alternative_processor"}
        wrs=original_grid(scene,original_catalogue[scene["landsat"]],hls_tokens,center=loc,directory=SPATIAL_WINDOWS)
        wrs["quantization"]=measured_scale
        native_10m={b:cut_sentinel(scene,item,s2_tokens,grid,b,directory=SPATIAL_WINDOWS)
                    for b in ("B04","B08","B8A")}
        return loaded|{"alternate":alternate,"wrs":wrs,"raw_native_assets":native_10m,"status":"ok"}

    records={}
    with ThreadPoolExecutor(max_workers=11) as pool:
        tasks={pool.submit(total_capture,case,item):(case["area"],case["day"])
               for case,item in zip(cases,original_msi,strict=True)}
        for p in as_completed(tasks):
            key=tasks[p]
            try:
                row=p.result()
            except (OSError,ValueError,KeyError,requests.RequestException) as error:
                row={"area":key[0],"day":key[1],"status":"read_error","error_type":type(error).__name__}
            records[key]=row
            print(key,row["status"],flush=True)
            write_json(RECEIPTS,{"freeze_sha256":checksum(FROZEN),"n_frozen_requests":len(cases),
                                 "dates":[records[k] for k in sorted(records)]})


def external_score():
    content=locked(False)
    raw=json.loads(RECEIPTS.read_bytes())
    if raw["freeze_sha256"]!=checksum(FROZEN) or len(raw["dates"])!=raw["n_frozen_requests"]:
        raise ValueError("Incomplete recorded acquisition or changed frozen dates")
    expected={(x["area"],x["day"]):(x["landsat"],x["sentinel"])
              for group in content["sites"].values() for x in group}
    if {(r["area"],r["day"]) for r in raw["dates"]}!=expected.keys():
        raise ValueError("Independent manifest differs from frozen area and date identifiers")
    EXPORT.mkdir(exist_ok=True)
    prior=pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    results=[]
    for r in raw["dates"]:
        key=r["area"],r["day"]
        if r["status"]=="ok":
            if (r["landsat"],r["sentinel"])!=expected[key]:
                raise ValueError("Native acquisition identity changed after freeze")
            scores=score_case(r,r["wrs"],r["alternate"],r,prior,True,EXPORT)
            print(key,scores["n"],len(scores["overlap_folds"]),flush=True)
            results.append(scores|{"acquisition":"ok"})
        else:
            results.append({"area":key[0],"day":key[1],"acquisition":r["status"],"overlap_folds":[]})
    table=date_table(results,32)
    summary=robust_summary(table)
    regions={a:robust_summary([d for d in table if d["area"]==a]) for a in EXTERNAL_AREAS}
    enough=min(r["n_dates"] for r in regions.values())>=content["minimum_external_days_each"]
    checks={"min_independent_dates":enough}
    if all(r["n_dates"] for r in regions.values()):
        outcomes=summary["mean_date_scores"]
        best=min(COMPARATORS,key=lambda v:outcomes[v]["ndvi_mae"])
        target=outcomes[CANDIDATE]
        contrast=summary["contrasts_to_primary_method"][best]["ndvi_mae"]
        checks |= {
            "overall_gain_at_least_point004_over_official":outcomes["official"]["ndvi_mae"]-target["ndvi_mae"]>=.004,
            "lower_error_than_refit_published":target["ndvi_mae"]<outcomes["published_red"]["ndvi_mae"],
            "lower_error_than_strongest_same_input":contrast["gain_over_control"]>0,
            "positive_for_both_areas_against_official_and_strongest":all(
                min(r["mean_date_scores"][name]["ndvi_mae"]-r["mean_date_scores"][CANDIDATE]["ndvi_mae"]
                    for name in ("official",best))>0 for r in regions.values()),
            "same_info_date_interval_wholly_positive":contrast["paired_dates_preserving_areas_95pct"][0]>0,
            "actual_threshold_area_gain_over_official":target["ndvi_above_point6_area_error_percentage_points"]<
                                             outcomes["official"]["ndvi_above_point6_area_error_percentage_points"],
        }
    result={"state":"passed_frozen_product_gates" if all(checks.values()) else "frozen_product_gates_incomplete",
            "primary_checks":checks,"paired_summary":summary,"sites":regions,"all_frozen_dates":results,
            "freeze_sha256":checksum(FROZEN)}
    write_json(RESULTS/"NATIVE_EXTERNAL_SCIENTIFIC_RESULTS.json",result)
    print(result["state"],checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","collect","score"))
    args=parser.parse_args()
    {"freeze":freeze,"collect":collect,"score":external_score}[args.phase]()
