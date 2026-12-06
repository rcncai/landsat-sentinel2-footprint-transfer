"""Run the unopened Iowa and Lublin comparison with a verified native PAN provider."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
import rasterio
from rasterio.enums import Resampling
from requests.exceptions import RequestException

import hls_v6_band_anchor_development as anchor
from hls_v6_blend_future_panel import OUT as SCREEN
from hls_v6_blend_level1_screen import OUT as LEVEL1
import hls_v6_blend_product as product
from hls_v6_direct_pan_alignment import acquire_green, original_displacement
import hls_v6_esri_pan_source as esri
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_geographic_validation import REFERENCE
import hls_v6_pan_geographic_validation as hls_transfer
from hls_v6_pareto_case import asset, evaluate as legacy_evaluate, NIRV_STATISTIC, write_raster
import hls_v6_pareto_statistics as rules
from hls_v6_pareto_validation import prior_centers
import hls_v6_paired_native_statistics as stats
from hls_v6_spatial_response import remap
from hls_v6_support_blend_ablation import OUT as DEVELOPMENT, replay as blend_scores
from hls_v5_products import checksum
from scientific_replay import compare_scientific_result, verify_source

LOCK = RESULTS/"PAN_BLEND_EXTERNAL_FREEZE.json"
PROTOCOL = RESULTS/"PAN_BLEND_EXTERNAL_PROTOCOL.md"
HLS = RESULTS/"PAN_BLEND_EXTERNAL_HLS_INPUTS.json"
PAN = RESULTS/"PAN_BLEND_EXTERNAL_PAN_ONLY_INPUTS.json"
ALIGN = RESULTS/"PAN_BLEND_EXTERNAL_ALIGNMENTS.json"
RECOVERY = RESULTS/"PAN_BLEND_EXTERNAL_SOURCE_RECOVERY.json"
OUT = RESULTS/"PAN_BLEND_EXTERNAL_RESULTS.json"
REPLAY = RESULTS/"PAN_BLEND_EXTERNAL_REPLAY.json"
EXT = R6/"pan_blend_external"
MAPS = RESULTS/"pan_blend_external_products"
CANDIDATE = anchor.EQUAL_BANDS
MATCHED = "same_blend_without_conserved_b8a_detail"
NO_NATIVE_PAN = "same_blend_without_pan_inside_native_branch"
GEODESIC = Geod(ellps="WGS84")
INTERPOLATION = "RSP_CubicConvolution"


def freeze():
    if LOCK.exists() or any((EXT/d).is_dir() for d in ("pan","hls","sen2cor")):
        raise FileExistsError("The two panels must remain unopened during registration")
    discovery = json.loads(SCREEN.read_bytes())
    choices = json.loads(esri.INDEX.read_bytes())
    tested = RESULTS/"PAN_BLEND_ESRI_REPROJECTION_AUDIT.json"
    check = [r for r in json.loads(tested.read_bytes())["samples"] if r["mode"]==INTERPOLATION]
    if len(check)!=2 or not all(r["highpass_correlation"]>=.98 and len(r["euclidean_shift_difference_to_prior_metres"])==2
                                and max(r["euclidean_shift_difference_to_prior_metres"])<1 for r in check):
        raise ValueError("Legacy PAN windows must first verify the numerical source projection")
    optical = {(r["area"],r["day"]):r for v in discovery["qualified_without_pan_pixels"].values() for r in v}
    centers, already = discovery["centers"], prior_centers()
    old_study = json.loads((RESULTS/"PARETO_INDEPENDENT_FREEZE.json").read_bytes())
    already.update(old_study["centers"])
    distance = {a: min(GEODESIC.inv(*p,*q)[2]/1000 for q in already.values()) for a,p in centers.items()}
    mutual = GEODESIC.inv(*centers["iowa_corn_belt"], *centers["lublin_upland"])[2]/1000
    if min(distance.values())<150 or mutual<500:
        raise ValueError("Independent geographic supports do not meet the fixed geographic screen")
    selected = {a:[] for a in centers}
    for row in choices["dates"]:
        a,d = row["area"],row["day"]
        scene = row["pan_record"]["LANDSAT_PRODUCT_ID"]
        if not scene.endswith("_T1"):
            continue
        area = optical[a,d]
        epsg = 32600+int(area["landsat"].split(".")[2][1:3])
        x,y = Transformer.from_crs(4326,epsg,always_xy=True).transform(*centers[a])
        px,py = round(x/15)*15,round(y/15)*15
        selected[a].append(area|{"pan_record":row["pan_record"],"pan_epsg":epsg,
                                 "pan_bbox":[px-4950,py-4950,px+4950,py+4950]})
    if min(map(len,selected.values()))<10:
        raise ValueError("At least ten nominated acquisition dates per region are necessary")
    old_v7 = {p:d for p,d in old_study["script_and_protocol_sha256"].items()
              if Path(p).name not in ("hls_v6_pareto_validation.py",)}
    own_list = (Path(__file__), PROTOCOL, DEVELOPMENT, SCREEN, LEVEL1, esri.INDEX, tested,
                ROOT/"scripts/hls_v6_blend_product.py",ROOT/"scripts/hls_v6_band_anchor_development.py",
                ROOT/"scripts/hls_v6_support_blend_ablation.py", ROOT/"scripts/hls_v6_esri_pan_source.py",
                ROOT/"scripts/hls_v6_pareto_validation.py")
    v7_controls = list(old_study["same_information_controls"])
    reopened = json.loads(DEVELOPMENT.read_bytes())["summary"]["all_open"]["mean_date_scores"]
    controls = sorted((set(v7_controls)|set(reopened))-{"official","published_red",CANDIDATE})
    match = {"operation":CANDIDATE,"sites":selected,"centers":centers,"source_metadata_sha256":discovery["hls_sources"],
             "script_and_protocol_sha256":old_v7|{p.relative_to(ROOT).as_posix():checksum(p) for p in own_list},
             "reference":"only the 32 separated Landsat donor pairs are used to estimate reflectance",
             "equal_blend_fraction":.5,"match_without_native_conservation":MATCHED,"donor_budget":32,
             "guard":"old .004 NDVI, new narrow leading .80 and NDVI .002 noninferiority; leave old decisions intact",
             "min_dates_per_region":5,"desired_dates_per_region":8,"ndvi_gain_over_official":.004,"ndvi_noninferiority_margin":.002,
             "nir_date_win_fraction":.8,"same_information_controls":controls,
             "pan_source":esri.SOURCE,"pan_interpolation":INTERPOLATION,"nearest_previous_window_km":distance,
             "between_regions_km":mutual,"time_utc":datetime.now(timezone.utc).isoformat()}
    write_json(LOCK,match)
    print("BLIND",checksum(LOCK),{a:len(v) for a,v in selected.items()},distance,mutual,flush=True)


def lock():
    record = json.loads(LOCK.read_bytes())
    for package in ("script_and_protocol_sha256","source_metadata_sha256"):
        for name,digest in record[package].items():
            verify_source(ROOT/name,digest)
    return record


@contextmanager
def settings():
    with patch.multiple(hls_transfer,REGISTRATION=LOCK,PROTOCOL=PROTOCOL,HLS_INPUTS=HLS,
                        SOURCE_REPAIR=RECOVERY,EXT=EXT,PAN_INPUTS=PAN,OBSERVATIONS=ALIGN,OUT=OUT,MAPS=MAPS):
        yield


def acquire_pan():
    selected = lock()
    (EXT/"pan").mkdir(parents=True,exist_ok=True)
    tasks = [(a,scene) for a,rows in selected["sites"].items() for scene in rows]

    def download(item):
        area, case = item
        stamp = case["day"]
        try:
            raster_path=EXT/"pan"/f"{area}_{stamp}_B8.tif"
            raw, query = esri.export(case["pan_bbox"],(660,660),case["pan_epsg"],
                                     case["pan_record"]["OBJECTID"],selected["pan_interpolation"])
            raster_path.write_bytes(raw)
            content={"area":area,"day":stamp,"pan_record":case["pan_record"],"export_parameters":query,
                     "p_bands":{"path":raster_path.relative_to(ROOT).as_posix(),"sha256":sha256(raw).hexdigest()}}
            print(area,stamp,"numeric B8",len(raw),flush=True)
            return content
        except (OSError, ValueError, RequestException) as problem:
            return {"area":area,"day":stamp,"error":str(problem)}

    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(download,tasks))
    write_json(PAN,{"freeze_sha256":checksum(LOCK),"pan_source":esri.SOURCE,"dates":results})
    print("B8 ready",sum("p_bands" in r for r in results),"/",len(results),flush=True)


def original_landsat_match(published, received):
    def identity(identifier):
        parts = identifier.split("_")
        return (parts[0], parts[2], parts[3], parts[-2], parts[-1])
    return identity(published)==identity(received)


def quality_product(row,bands):
    verify_source(ROOT/bands["path"],bands["sha256"])
    with rasterio.open(ROOT/bands["path"]) as raster:
        grid=raster.shape,raster.transform,raster.crs
        present=raster.read(1,masked=True).filled(-9999)>0
    flag, source=asset(row["layers"],"l","Fmask")
    exact=remap(flag,source[1],source[2],*grid,Resampling.nearest)
    bad = (~np.isfinite(exact) | ((np.nan_to_num(exact,nan=255).astype(np.uint8)&63)!=0) | ~present)
    bits = EXT/"pan"/f"{row['area']}_{row['day']}_Fmask_on_PAN_grid.tif"
    return write_raster(bits,grid,bad[np.newaxis],("L30 quality, 0 clear and spatially supported",),dtype="int16")


def align():
    selected = lock()
    optical, actual = (json.loads(p.read_bytes()) for p in (HLS,PAN))
    if not all(r["freeze_sha256"]==checksum(LOCK) for r in (optical,actual)):
        raise ValueError("All acquisition manifests must be attached to the same freeze")
    observed={(r["area"],r["day"]):r for r in actual["dates"]}
    green=acquire_green(optical["dates"],EXT)
    fits={}
    exclusions={}
    masks={}
    for row in optical["dates"]:
        key=row["area"],row["day"]
        ident=":".join(key)
        archive=observed[key]
        if row["status"]!="ok" or "p_bands" not in archive:
            exclusions[ident]=row["status"] if row["status"]!="ok" else archive["error"]
            continue
        if not original_landsat_match(archive["pan_record"]["LANDSAT_PRODUCT_ID"],row["wrs"]["landsat_c2"]):
            exclusions[ident]="Exact OLI platform/path-row/day/tier mismatch between PAN and the L30 source"
            continue
        entry={"p_bands":archive["p_bands"],"p_mask":quality_product(row,archive["p_bands"])}
        masks[ident]=entry
        try:
            fits[ident] = original_displacement(row,green[ident],entry)
            print(ident,"measured independently",flush=True)
        except ValueError as unsupported:
            exclusions[ident]=str(unsupported)
            print(ident,"excluded:",unsupported,flush=True)
    write_json(ALIGN,{"freeze_sha256":checksum(LOCK),"measured":fits,"missing":exclusions,"green":green,"source_crops":masks})


def methods_and_diagnostics(case, shifts, spectra, *, identity):
    measured = legacy_evaluate(case,shifts,spectra)
    record = {"area":identity["area"],"site":identity["area"],"day":identity["day"],
              "overlap_folds":measured["overlap_folds"]}
    reopened = blend_scores(case,record,shifts,spectra)
    for original, row in zip(measured["overlap_folds"],reopened["overlap_folds"],strict=True):
        reference = row["limited_donor_scores"]["32"]
        current = original["limited_donor_scores"]["32"]
        original["limited_donor_scores"]["32"] = current|reference
    return record|{k:v for k,v in measured.items() if k!="overlap_folds"}


def summarize(records, predeclared):
    dates=rules.table(records)
    with patch.multiple(stats, METRICS=stats.METRICS+(NIRV_STATISTIC,), CANDIDATE=CANDIDATE):
        total=stats.robust_summary(dates)
        by_region={a:stats.robust_summary([r for r in dates if r["area"]==a]) for a in predeclared["sites"]}
    gate={"min_independent_dates":all(s["n_dates"]>=predeclared["min_dates_per_region"] for s in by_region.values())}
    if not dates or not all(r["n_dates"] for r in by_region.values()):
        return {"checks":gate,"summary":total,"regions":by_region}
    controls=predeclared["same_information_controls"]
    point=total["mean_date_scores"]
    # The alternative named equal-native-and-coarse-NIR has analytically identical NIR pixels.
    pools={"nir_mae":[k for k in controls if k!=anchor.EQUAL_NIR],"ndvi_mae":controls,NIRV_STATISTIC:controls}
    best={m:min(choice,key=lambda n:point[n][m]) for m,choice in pools.items()}
    all_effects=total["contrasts_to_primary_method"]
    benefit=all_effects["official"]["ndvi_mae"]
    ndvi_control=all_effects[best["ndvi_mae"]]["ndvi_mae"]
    facets=[r for r in records if r["overlap_folds"]]
    independent=rules.swir_summary(facets)
    def positive(effect):
        return min(effect["average_by_area"].values())>0 and rules.supported_gain(effect)
    gate.update({
        "official_ndvi_gain_and_two_regions":benefit["gain_over_control"]>=predeclared["ndvi_gain_over_official"] and positive(benefit),
        "narrow_nir_positive_against_matched_support_ablation":rules.nir_advantage(all_effects[MATCHED]["nir_mae"],len(dates),predeclared["nir_date_win_fraction"]),
        "narrow_nir_positive_against_strongest_same_input":rules.nir_advantage(all_effects[best["nir_mae"]]["nir_mae"],len(dates),predeclared["nir_date_win_fraction"]),
        "ndvi_noninferior_to_strongest_same_input":rules.supported_gain(ndvi_control,-predeclared["ndvi_noninferiority_margin"])
            and min(ndvi_control["average_by_area"].values())>-predeclared["ndvi_noninferiority_margin"],
        "nirv_improves_official_and_strongest_same_input":all(positive(all_effects[m][NIRV_STATISTIC]) for m in ("official",best[NIRV_STATISTIC])),
        "all_emitted_native_supports_conserved":all(r["conserved_support"]["max_20m_recombined_mean_error"]<=1e-7 for r in facets),
        "independent_swir_geometry":all(independent.get(a,{}).get("gain_vs_reverse",0)>0 for a in predeclared["sites"]),
    })
    return {"checks":gate,"summary":total,"regions":by_region,"strongest_same_information":best,
            "independent_swir_features":independent,"legacy_support_effect_by_observed_heterogeneity":rules.heterogeneity(facets),
            "n_complete_native_20m_footprints":sum(r["conserved_support"]["complete_20m_footprints"] for r in facets),
            "n_withheld_quadrants":sum(len(r["overlap_folds"]) for r in facets)}


def cases():
    fixed = lock()
    data, geometry, pan = (json.loads(p.read_bytes()) for p in (HLS,ALIGN,PAN))
    if not all(q["freeze_sha256"]==checksum(LOCK) for q in (data, geometry, pan)):
        raise ValueError("Native, panchromatic and angle manifests diverged from the freeze")
    sources = {(r["area"],r["day"]):r for r in data["dates"]}
    planned = {(a,r["day"]):(r["landsat"],r["sentinel"]) for a,v in fixed["sites"].items() for r in v}
    if planned.keys()!=sources.keys() or any(planned[k]!=(r["landsat"],r["sentinel"]) for k,r in sources.items()):
        raise ValueError("An unlocked or substituted optical date reached the scoring entry point")
    return fixed,sources,geometry


def measure():
    fixed,sources,geo=cases()
    sample=pd.read_csv(REFERENCE)
    rows=[]
    for key,case in sources.items():
        a,d=key
        tag=":".join(key)
        if tag in geo["measured"]:
            row = methods_and_diagnostics(case,geo["measured"][tag],sample,identity={"area":a,"day":d})
        else:
            row={"area":a,"site":a,"day":d,"overlap_folds":[],"exclusion":geo["missing"].get(tag,"unavailable")}
        row.update({m:case[m] for m in ("landsat_platform","sentinel_platform","landsat","sentinel")})
        rows.append(row)
        print(a,d,len(row["overlap_folds"]),flush=True)
    result = summarize(rows,fixed)
    write_json(OUT,{"freeze_sha256":checksum(LOCK),"all_frozen_dates":rows,"operation":CANDIDATE,
                    "state":"all_operational_metrics_passed" if all(result["checks"].values()) else "frozen_acceptance_incomplete"}|result)
    print({a:z["n_dates"] for a,z in result["regions"].items()},result["checks"],flush=True)


def replay():
    fixed,sources,geo=cases()
    result=json.loads(OUT.read_bytes())
    verify_source(LOCK,result["freeze_sha256"])
    spectra=pd.read_csv(REFERENCE)
    check=lambda a,b:compare_scientific_result(".json",json.dumps(a).encode(),json.dumps(b).encode())
    count_hash=0
    new=[]
    count=0
    for older in result["all_frozen_dates"]:
        key=older["site"],older["day"]
        tag=":".join(key)
        if tag not in geo["measured"]:
            new.append(older)
            continue
        given=sources[key]
        green=geo["green"][tag]
        pan=geo["source_crops"][tag]
        for source in (*with_asset_receipts(given),*pan.values(),green):
            verify_source(ROOT/source["path"],source["sha256"])
            count_hash += 1
        recomputed=original_displacement(given,green,pan)
        check(geo["measured"][tag],recomputed)
        actual=methods_and_diagnostics(given,recomputed,spectra,identity=older)
        check({k:older[k] for k in actual},actual)
        new.append(older|actual)
        count += 1
    summary=summarize(new,fixed)
    check({k:result[k] for k in summary},summary)
    outputs={}
    for a in sorted(fixed["sites"]):
        candidates=[r for r in new if r["area"]==a and r["overlap_folds"]]
        if not candidates: continue
        row=max(candidates,key=lambda r:sum(f["n"] for f in r["overlap_folds"]))
        key=row["site"],row["day"]
        outputs[a]=product.issue(sources[key],geo["measured"][":".join(key)],row,MAPS)
    write_json(REPLAY,{"freeze_sha256":result["freeze_sha256"],"dates_remeasured":count,
                       "original_hashes_rechecked":count_hash,"verified_checks":summary["checks"],
                       "sample_products":outputs})
    print("Independent source number",count,count_hash,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    activities={"freeze":freeze,"collect-hls":hls_transfer.collect_hls,"collect-pan":acquire_pan,
                "align":align,"score":measure,"replay":replay}
    parser.add_argument("action",choices=activities)
    action=parser.parse_args().action
    if action=="collect-hls":
        with settings():
            activities[action]()
    else:
        activities[action]()
