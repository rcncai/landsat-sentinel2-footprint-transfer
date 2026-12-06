"""Independently aggregate the V8 evidence by date, geography and real switch interval."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HLS = ROOT / "results" / "hls_v6"
BASE = ROOT / "deliverables" / "hls_v8_final"
DATA = BASE / "data"
L8 = HLS / "landsat8_c1_external"
L9 = HLS / "sedoo_pan_external"
AIR = HLS / "airborne_response_witness"
MATCHED = "whole_area_identical_estimator_pan_on_30m_footprints"
DIRECT = "whole_area_identical_estimator_native_15m_pan"
VISIBLE = "whole_area_visible_30m_displacement"
SWIR = "whole_area_swir1_displacement"
MIXED = "whole_area_equal_mean_swir1_visible_displacement"
AREA = "integrated_oli_wrs_nir_footprint_without_native_warp"
BILINEAR = "same_blend_without_pan_inside_native_branch"
COARSE = "integrated_oli_wrs_nir_footprint_without_b8a_detail"
MEASURES = ("red_mae", "nir_mae", "ndvi_mae", "nirv_mae")


def load(file):
    return json.loads(file.read_bytes())


def save(file, item):
    file.write_text(json.dumps(item,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def verify(file, expected):
    if digest(file)!=expected:
        raise ValueError(f"Receipt mismatch in {file}")


def fold_dates(rows):
    answer = []
    for r in rows:
        folds = [f["limited_donor_scores"]["32"] for f in r["overlap_folds"] if "32" in f.get("limited_donor_scores",{})]
        if folds:
            metrics = {n:{k:fmean(x[n][k] for x in folds) for k in MEASURES} for n in folds[0]}
            answer.append({"area":r["area"],"day":r["day"],"scores":metrics})
    if len({(r["area"],r["day"]) for r in answer})!=len(answer):
        raise ValueError("Duplicate date in independent aggregation")
    return answer


def effect(rows, key, chosen, control):
    groups = {}
    for record in rows:
        row = record["scores"]
        groups.setdefault(record["area"],[]).append(row[control][key]-row[chosen][key])
    rng = np.random.default_rng(96081)
    resamples = np.column_stack([rng.choice(g,(25000,len(g)),replace=True).mean(axis=1) for g in groups.values()])
    most = resamples @ np.asarray([len(g)/len(rows) for g in groups.values()])
    shuffled = np.take_along_axis(resamples,rng.integers(0,len(groups),size=resamples.shape),axis=1).mean(axis=1)
    scores = [record["scores"] for record in rows]
    return {"control":control, "control_mae":fmean(s[control][key] for s in scores), "final_mae":fmean(s[chosen][key] for s in scores),
            "gain":fmean(x for g in groups.values() for x in g),"wins":sum(x>0 for g in groups.values() for x in g),"n":len(rows),
            "regional_n":{k:len(v) for k,v in groups.items()},"regional_gain":{k:fmean(v) for k,v in groups.items()},
            "date_ci95":np.quantile(most,[.025,.975]).tolist(),"area_date_ci95":np.quantile(shuffled,[.025,.975]).tolist()}


def strongest(rows, final, metric):
    choices = set.intersection(*(set(r["scores"]) for r in rows)) - {final,"official"}
    return min(sorted(choices),key=lambda n:fmean(r["scores"][n][metric] for r in rows))


def controls(rows, chosen, domain, metrics):
    methods = set.intersection(*(set(r["scores"]) for r in rows))
    for metric in metrics:
        best = strongest(rows,chosen,metric)
        ranking = sorted(methods,key=lambda k:(fmean(r["scores"][k][metric] for r in rows),k))
        for i,method in enumerate(ranking,start=1):
            e = effect(rows,metric,chosen,method)
            label = role(method,chosen)
            yield {"evaluation":domain,"metric":metric,"method":method,"role":label,"rank_among_recorded_methods":i,
                   "best_alternative":method==best,"mae_or_fraction":e["control_mae"],"final_mae_or_fraction":e["final_mae"],
                   "control_minus_final":e["gain"],"final_wins":e["wins"],"paired_units":e["n"],
                   "fixed_area_ci95_lower":e["date_ci95"][0],"fixed_area_ci95_upper":e["date_ci95"][1],
                   "region_resampled_ci95_lower":e["area_date_ci95"][0],"region_resampled_ci95_upper":e["area_date_ci95"][1],
                   "region_effect":json.dumps(e["regional_gain"],sort_keys=True)}


def role(method, final):
    if method==final:
        return "selected documented internal implementation"
    if method=="official":
        return "operational product"
    if method in (DIRECT,"actual_15m_pan_geometry","original_15m_pan",BILINEAR,COARSE) or "zero" in method or "opposite" in method:
        return "matched ablation or falsification control"
    if method in (SWIR,VISIBLE,MIXED,"same_day_swir1","native_30m_visible","mean_swir1_visible") or "phase_correlation" in method or "common_30m_cubic" in method:
        return "competitive or conventional registration control"
    if "ridge" in method or "published" in method:
        return "equal-budget regression or published conversion control"
    return "other registered implementation or control"


def historical():
    first = HLS/"PAN_SIMPLE_GEOGRAPHIC_RESULTS.json"
    blend = HLS/"PAN_BLEND_EXTERNAL_RESULTS.json"
    area = HLS/"PAN_AREA_EXTERNAL_RESULTS.json"
    bright = HLS/"PAN_AREA_BRIGHTNESS_EXTERNAL_RESULTS.json"
    fresh = HLS/"native_area_fresh"/"NATIVE_PRODUCT_RESULTS.json"
    final = L8/"FIRST_INDEPENDENT_PRODUCT_SCORES.json"
    paths = (first,blend,area,bright,fresh,final)
    entries = []
    for path,protocol,(summary,key) in zip(paths,(
        HLS/"PAN_SIMPLE_GEOGRAPHIC_FREEZE.json",HLS/"PAN_BLEND_EXTERNAL_FREEZE.json",HLS/"PAN_AREA_EXTERNAL_FREEZE.json",
        HLS/"PAN_AREA_BRIGHTNESS_EXTERNAL_FREEZE.json",HLS/"native_area_fresh"/"NATIVE_PRODUCT_REGISTRATION.json",L8/"PROSPECTIVE_PRODUCT_FREEZE.json"),
        (("paired_summary",None),("summary",None),("summary",None),("all",AREA), ("stable_same_day_results","registration"),("same_day",MATCHED)),strict=True):
        r,p = load(path),load(protocol)
        selected = r[summary].get("summary",r[summary]); methods = selected["mean_date_scores"]
        candidate = p["candidate_local_model"] if key=="registration" else key or r["operation"]
        verify(protocol,r.get("freeze_sha256",r.get("registration_sha256")))
        a,b = methods["official"]["ndvi_mae"],methods[candidate]["ndvi_mae"]
        entries.append({"result":path.relative_to(ROOT).as_posix(),"protocol":protocol.relative_to(ROOT).as_posix(),
                        "scientific_protocol_sha256":digest(protocol),"candidate":candidate,
                        "original_frozen_primary":p.get("candidate",p.get("operation",p.get("candidate_local_model"))),
                        "scored":selected["n_by_area"],"official_ndvi_mae":a,"ndvi_mae":b,"relative_gain":(a-b)/a})
    return entries


def airborne():
    names = ("BIOSCAPE_INDEPENDENT_CROSS_PLATFORM_AND_SPATIAL_HEADROOM.json","BIOSCAPE_VEGETATION_INDEPENDENT_RESULTS.json","NEON_SJER_1M_SPATIAL_HEADROOM.json")
    east_west, veg, neon = [load(AIR/n) for n in names]
    specimens = [(u["identifier"],"all",u["physical_nir_headroom"]) for u in east_west["sites"]]
    u = veg["sites"][0]
    specimens.extend(((u["identifier"],"vegetation",u["physical_nir_headroom"]),(neon["identifier"],"vegetation",neon["physical_nir_headroom"])))
    answer = []
    for name, stratum, obs in specimens:
        phases = [r[stratum]["estimates"] for r in obs["phase_results"]]
        values = {k:median(r[k]["spatial_only_error"]["mae"] for r in phases) for k in phases[0]}
        a,b = values["native20_area"],values["conserved_b08_detail"]
        answer.append({"site":name,"support":stratum,"phase_count":len(phases),"mae_median":values,"relative_gain":(a-b)/a,
                       "phases_improved":sum(r["native20_area"]["spatial_only_error"]["mae"]>r["conserved_b08_detail"]["spatial_only_error"]["mae"] for r in phases)})
    return answer


def replay_neon():
    import hls_v6_airborne_witness_replay as witness
    from scientific_replay import compare_scientific_result

    compact = witness.read(witness.EXTRACT_RECEIPT)
    instrument_bands, grid = witness.panel.load_airborne(compact)
    actual = witness.panel.headroom(instrument_bands,grid,"Landsat-9:B5")
    recorded = witness.read(witness.NEON)["physical_nir_headroom"]
    compare_scientific_result(".json",json.dumps(recorded).encode(),json.dumps(actual).encode())
    print("NEON: 16 original sampling phases reproduced from the measured 1 m instrument bands",flush=True)


def run():
    DATA.mkdir(parents=True,exist_ok=True)
    current = load(L8/"FIRST_INDEPENDENT_PRODUCT_SCORES.json")
    previous = load(L9/"PRODUCT_PAN_RESOLUTION_ATTRIBUTION.json")
    registered = load(L8/"PROSPECTIVE_PRODUCT_FREEZE.json")
    assert registered["new_optical_scores_at_freeze"]==0 and MATCHED in registered["strongest_same_information_controls"]
    assert all(not({DIRECT,MATCHED} & set(r["alternative_displacement_fallbacks"])) for r in current["dates"])
    same,switch = fold_dates(current["dates"]),current["intervals"]
    combined_same,combined_switch = fold_dates(previous["dates"])+same,previous["intervals"]+switch
    original_geom = load(L8/"TWO_LANDSAT_PLATFORMS_MATCHED_PAN_GEOMETRY.json")["dates"]
    benchmark = load(DATA/"V8_COMPARATOR_RESULTS.json")
    verify(DATA/"V8_COMPARATOR_PROTOCOL.json",benchmark["lock_sha256"])
    comparison = benchmark["dates"]
    compare_recent = [r for r in comparison if r["panel"]=="Landsat 8 prospective cohort"]
    controlled = ((same,MATCHED,"prospective_same_day_32_donors",MEASURES),(switch,MATCHED,"prospective_actual_90m_switch",("mae","direction_disagreement_fraction")),
                  (compare_recent,"registered_matched_30m_pan","V8_post_disclosure_geometry_on_prospective_cohort",("mae",)),
                  (comparison,"registered_matched_30m_pan","V8_post_disclosure_geometry_four_regions",("mae",)))
    lines = [v for config in controlled for v in controls(*config)]
    with (BASE/"STRONG_BASELINE_MATRIX.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=tuple(lines[0])); writer.writeheader(); writer.writerows(lines)
    l8_paired = {f"{cohort}.{m}":{v:effect(rows,m,MATCHED,v) for v in dict.fromkeys(("official",DIRECT,VISIBLE,SWIR,MIXED,strongest(rows,MATCHED,m)))}
                 for cohort,rows,metrics in (("same",same,MEASURES),("switch",switch,("mae","direction_disagreement_fraction"))) for m in metrics}
    geometry_fixed = {p:effect(v,"mae","same_pan_at_30m","actual_15m_pan_geometry") for p,v in (
        ("all",original_geom), ("Landsat 8 only",[r for r in original_geom if r["sensor"]=="Landsat 8"]))}
    area1 = fold_dates(load(HLS/"PAN_AREA_EXTERNAL_RESULTS.json")["all_frozen_dates"])
    area2 = fold_dates(load(HLS/"PAN_AREA_BRIGHTNESS_EXTERNAL_RESULTS.json")["dates"])
    area_paired = {f"{m}.{control}":effect(area1+area2,m,AREA,control) for m in ("nir_mae","nirv_mae") for control in (BILINEAR,COARSE)}
    dev = fold_dates(load(HLS/"PAN_BLEND_AREA_ALL_DEVELOPMENT.json")["rows"]["all_open"])
    facts = {"final_method":MATCHED,"retained_original_frozen_primary":registered["candidate"],
             "historical_models":historical(),"prospective":l8_paired,"v8_conventional_geometry":{k:effect(compare_recent,"mae","registered_matched_30m_pan",k) for k in compare_recent[0]["scores"]},
             "original_geometry_match_vs_actual_15m":geometry_fixed,
             "area_resampling_kernel_vs_cubic_on_identical_training_mask":effect(compare_recent,"mae",
                 "refit_matched_30m_same_common_training_mask","common_30m_cubic_same_subpixel_estimator"),
             "combined_matched_23_same_day_22_switch":{m:effect(combined_same if m!="mae" else combined_switch,m,MATCHED,DIRECT) for m in ("nir_mae","ndvi_mae","mae")},
             "area_matched_four_regions":area_paired,"open_development_96":effect(dev,"nir_mae",AREA,BILINEAR),
             "native_support_scored_20m_footprints":sum(r["conserved_support"]["complete_20m_footprints"] for r in current["dates"]),
             "native_support_max_abs_error":max(r["conserved_support"]["max_20m_recombined_mean_error"] for r in current["dates"]),
             "airborne_controlled_reconstruction":airborne()}
    published = load(L8/"TWO_LANDSAT_PLATFORMS_MATCHED_PAN_PRODUCTS.json")
    for label,scope in (("same_day","same"),("actual_nirv_switch","switch")):
        aggregate = published["prospective_secondary_comparison"][label]["mean_date_scores"]
        for m,expected in aggregate[MATCHED].items():
            np.testing.assert_allclose(l8_paired[f"{scope}.{m}"]["official"]["final_mae"],expected,rtol=0.,atol=1e-13)
    if [facts["open_development_96"]["wins"],area_paired[f"nir_mae.{BILINEAR}"]["wins"],geometry_fixed["all"]["wins"]]!=[96,39,23]:
        raise ValueError("An inherited mechanism count did not independently reproduce")
    save(DATA/"V8_INDEPENDENT_NUMERICAL_REPLAY.json",facts)
    print("Recomputed 96 development dates, 39 operator-matched dates, 23 geometry dates, 12 frozen product dates and 11 real switches",flush=True)
    return facts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--neon",action="store_true",help="Replay the controlled area experiment from independent 1 m band fields")
    if cli.parse_args().neon:
        replay_neon()
    else:
        run()
