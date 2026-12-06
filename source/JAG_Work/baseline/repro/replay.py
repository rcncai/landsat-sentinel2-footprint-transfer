"""Replay HLS V9 publication numbers from archived V8 per-unit records."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median

import numpy as np
from scipy.stats import spearmanr

METHODS = {
    "HLS": "official",
    "A": "integrated_oli_wrs_nir_footprint_without_native_warp",
    "B": "whole_area_identical_estimator_pan_on_30m_footprints",
    "R": "matched_area_ordinary_two_observation_ridge_bandwise_gain",
    "G1": "whole_area_visible_30m_displacement",
    "G2": "whole_area_equal_mean_swir1_visible_displacement",
    "G15": "whole_area_identical_estimator_native_15m_pan",
    "SWIR1": "whole_area_swir1_displacement",
    "Cov": "cross_band_common_gain_with_measured_covariance",
}
SAME = ("red_mae", "nir_mae", "ndvi_mae", "nirv_mae")
SWITCH = ("mae", "direction_disagreement_fraction")
L8 = Path("results/hls_v6/landsat8_c1_external")
AIR = Path("results/hls_v6/airborne_response_witness")
V8 = Path("deliverables/hls_v8_final")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(out, name, rows):
    with (out / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, records):
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def average_dates(records):
    result = []
    for date in records:
        folds = [x for x in date["overlap_folds"] if "32" in x["limited_donor_scores"]]
        if not folds:
            continue
        values = [x["limited_donor_scores"]["32"] for x in folds]
        assert all(v.keys() == values[0].keys() for v in values)
        scores = {k: {metric: fmean(f[k][metric] for f in values) for metric in SAME}
                  for k in values[0]}
        result.append(dict(area=date["area"], day=date["day"], folds=len(folds),
                           pixels=sum(x["n"] for x in folds), scores=scores))
    assert len({(r["area"], r["day"]) for r in result}) == len(result)
    return result


def contrast(rows, metric, chosen, control):
    by_region = {}
    for row in rows:
        a, b = row["scores"][control][metric], row["scores"][chosen][metric]
        by_region.setdefault(row["area"], []).append((a, b))
    differences = [np.asarray(pairs) @ np.array([1.0, -1.0]) for pairs in by_region.values()]
    rng = np.random.default_rng(96081)
    boot = np.column_stack([rng.choice(d, (25_000, len(d)), replace=True).mean(axis=1)
                            for d in differences])
    fixed = boot @ np.array([len(d) / len(rows) for d in differences])
    # The inherited sensitivity draws indices from pre-resampled regional means.
    random_areas = rng.integers(0, len(differences), size=boot.shape)
    resampled = np.take_along_axis(boot, random_areas, axis=1).mean(axis=1)
    a = fmean(x for pairs in by_region.values() for x, _ in pairs)
    b = fmean(y for pairs in by_region.values() for _, y in pairs)
    return dict(metric=metric, method=chosen, comparator=control, comparator_mean=a, method_mean=b,
                gain=a-b, relative_gain=(a-b)/a if a else None,
                wins=sum(int((d>0).sum()) for d in differences),
                n=len(rows), fixed_low=float(np.quantile(fixed, .025)), fixed_high=float(np.quantile(fixed, .975)),
                region_low=float(np.quantile(resampled, .025)), region_high=float(np.quantile(resampled, .975)),
                by_region={k: dict(n=len(p), wins=sum(x>y for x,y in p), comparator_mean=fmean(x for x,y in p),
                                   method_mean=fmean(y for x,y in p)) for k,p in by_region.items()})


def full_csv(rows, prefix, labels, metrics):
    return [dict({k: row[k] for k in labels}, method=name, **{k: scores[k] for k in metrics})
            for row in rows for name, scores in row["scores"].items()]


def air_rows(root):
    east_west = load(root/AIR/"BIOSCAPE_INDEPENDENT_CROSS_PLATFORM_AND_SPATIAL_HEADROOM.json")
    vegetation = load(root/AIR/"BIOSCAPE_VEGETATION_INDEPENDENT_RESULTS.json")
    neon = load(root/AIR/"NEON_SJER_1M_SPATIAL_HEADROOM.json")
    fields = [(r, "all") for r in east_west["sites"]]
    fields.extend([(vegetation["sites"][0], "vegetation"), (neon, "vegetation")])
    records = []
    for field, stratum in fields:
        for phase in field["physical_nir_headroom"]["phase_results"]:
            scores = phase[stratum]["estimates"]
            records.append(dict(field=field["identifier"], stratum=stratum, dy=phase["dy"], dx=phase["dx"],
                coarse=scores["native20_area"]["spatial_only_error"]["mae"],
                conserved=scores["conserved_b08_detail"]["spatial_only_error"]["mae"]))
    return records


def feasibility(root):
    relief = root/"results/hls_v6/relief_independent"
    eligibility = load(relief/"TARGET_INDEPENDENT_PAN_GEOMETRY.json")
    outcome = load(relief/"FIRST_INDEPENDENT_RELIEF_OUTCOME.json")
    exposed = {(r["area"],r["day"]) for r in outcome["dates"]}
    rows = [dict(region=r["area"], date=r["day"], original_geometry_status=r["status"],
                 already_scored=(r["area"],r["day"]) in exposed) for r in eligibility["dates"]]
    assert len(rows)==12 and sum(r["original_geometry_status"]=="scored_geometry" for r in rows)==2
    assert not any(r["original_geometry_status"]=="scored_geometry" and not r["already_scored"] for r in rows)
    return rows


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    f = root/L8/"FIRST_INDEPENDENT_PRODUCT_SCORES.json"
    freeze = root/L8/"PROSPECTIVE_PRODUCT_FREEZE.json"
    data, plan = load(f), load(freeze)
    assert digest(freeze)==data["freeze_sha256"]
    old = load(root/V8/"data/V8_INDEPENDENT_NUMERICAL_REPLAY.json")
    assert plan["new_optical_scores_at_freeze"]==0 and METHODS["B"] in plan["strongest_same_information_controls"]
    assert plan["candidate"]==METHODS["Cov"]
    same = average_dates(data["dates"])
    switch = data["intervals"]
    assert (len(same), sum(r["folds"] for r in same),sum(r["pixels"] for r in same))==(12,48,189081)
    assert len(switch)==11 and sum(r["n_90m_cells"] for r in switch)==16949
    used = [(r["area"],d) for r in switch for d in r["dates"]]
    assert len(set(used))==len(used)
    assert all(not ({METHODS["B"],METHODS["G15"]} & set(r["alternative_displacement_fallbacks"]))
               for r in data["dates"])
    assert all(len(r["scores"])==71 for r in switch)

    comparisons = {}
    tall = []
    for domain, rows, metrics in (("same",same,SAME),("switch",switch,SWITCH)):
        for metric in metrics:
            contrasts = {k: contrast(rows,metric,METHODS["B"],key) for k,key in METHODS.items()}
            ordered = sorted(rows[0]["scores"], key=lambda m: (fmean(r["scores"][m][metric] for r in rows),m))
            for idx, key in enumerate(ordered,1):
                value=contrast(rows, metric, METHODS["B"], key)
                tall.append(dict(domain=domain, rank=idx, **{k:v for k,v in value.items() if k!="by_region"},
                                 by_region=json.dumps(value["by_region"],sort_keys=True)))
            label = f"{domain}.{metric}"
            references = old["prospective"][label]
            for rec in contrasts.values():
                c=rec["comparator"]
                if c in references:
                    ref=references[c]
                    np.testing.assert_allclose([rec["method_mean"],rec["comparator_mean"],rec["gain"],rec["region_low"],
                                                rec["region_high"],rec["fixed_low"],rec["fixed_high"]],
                                               [ref["final_mae"],ref["control_mae"],ref["gain"],*ref["area_date_ci95"],*ref["date_ci95"]],
                                               atol=1e-13,rtol=0)
            comparisons[label]={"contrasts":contrasts,"lowest":ordered[0],"method_count":len(ordered)}

    geo=load(root/L8/"TWO_LANDSAT_PLATFORMS_MATCHED_PAN_GEOMETRY.json")["dates"]
    old_product=load(root/"results/hls_v6/sedoo_pan_external/PRODUCT_PAN_RESOLUTION_ATTRIBUTION.json")
    area_source=root/"results/hls_v6"
    old_area=[
        *average_dates(load(area_source/"PAN_AREA_EXTERNAL_RESULTS.json")["all_frozen_dates"]),
        *average_dates(load(area_source/"PAN_AREA_BRIGHTNESS_EXTERNAL_RESULTS.json")["dates"])]
    ablations = {}
    for label, rows in [("all",geo),("prospective",[r for r in geo if r["sensor"]=="Landsat 8"]),
                        ("retrospective",[r for r in geo if r["sensor"]=="Landsat 9"])]:
        ablations["geometry_"+label]=contrast(rows,"mae","same_pan_at_30m","actual_15m_pan_geometry")
    for metric,rows in (("nir_mae",average_dates(old_product["dates"])+same),
                        ("ndvi_mae",average_dates(old_product["dates"])+same),
                        ("mae",old_product["intervals"]+switch)):
        ablations["both_panels_"+metric] = contrast(rows,metric,METHODS["B"],METHODS["G15"])
    for metric in ("nir_mae","nirv_mae"):
        for label, ctrl in (("bilinear","same_blend_without_pan_inside_native_branch"),
                            ("coarse","integrated_oli_wrs_nir_footprint_without_b8a_detail")):
            ablations[f"component_{metric}_{label}"]=contrast(old_area,metric,METHODS["A"],ctrl)
    benchmark=load(root/V8/"data/V8_COMPARATOR_RESULTS.json")
    assert benchmark["lock_sha256"]==digest(root/V8/"data/V8_COMPARATOR_PROTOCOL.json")
    comp=[r for r in benchmark["dates"] if r["panel"]=="Landsat 8 prospective cohort"]
    for key in comp[0]["scores"]:
        ablations["v8_"+key]=contrast(comp,"mae","registered_matched_30m_pan",key)
    ablations["v8_kernel_only"]=contrast(comp,"mae","refit_matched_30m_same_common_training_mask",
                                          "common_30m_cubic_same_subpixel_estimator")
    airborne=air_rows(root)
    field_summary={}
    for name in dict.fromkeys(r["field"] for r in airborne):
        rows=[r for r in airborne if r["field"]==name]
        a=median(r["coarse"] for r in rows)
        b=median(r["conserved"] for r in rows)
        field_summary[name]=dict(coarse=a,conserved=b,relative_gain=(a-b)/a,n_phases=len(rows),
                                 wins=sum(r["coarse"]>r["conserved"] for r in rows))
    offsets=load(root/L8/"INDEPENDENT_PAN_GEOMETRY.json")["dates"]
    props={}
    for r in offsets:
        halves=r["offsets"]
        props[r["area"],r["day"]] = fmean(
            math.dist(a["measurement_shift_row_col_metres"],b["measurement_shift_row_col_metres"])
            for a,b in zip(halves["same_pan_at_30m"],halves["visible_and_swir1_mean_geometry"],strict=True))
    diagnostic=[]
    for r in switch:
        s=r["scores"]
        diagnostic.append(dict(area=r["area"], sentinel_day=r["sentinel_day"],
            disagreement_m=props[r["area"],r["sentinel_day"]],
            **{f"{k}_minus_B":s[METHODS[k]]["mae"] - s[METHODS["B"]]["mae"] for k in ("A","R","G1","G2")}))
    diagnostics={k:float(spearmanr([r["disagreement_m"] for r in diagnostic],
                                    [r[f"{k}_minus_B"] for r in diagnostic]).statistic) for k in ("A","R","G1","G2")}
    footprint_n=sum(d["conserved_support"]["complete_20m_footprints"] for d in data["dates"])
    footprint_max=max(d["conserved_support"]["max_20m_recombined_mean_error"] for d in data["dates"])
    assert footprint_n==796772 and footprint_max==2.220446049250313e-16
    by_day=[]
    for r in switch:
        by_day.append(r | {"start":r["dates"][0],"end":r["dates"][1]})

    write_csv(out,"COMPARISON_MATRIX_REPLAY.csv",tall)
    write_csv(out,"same_day_all_scores.csv",full_csv(same,"date",("area","day","folds","pixels"),SAME))
    write_csv(out,"switch_all_scores.csv",full_csv(by_day,"interval",("area","start","end","sentinel_day","n_90m_cells","n_30m_pixels"),SWITCH))
    write_csv(out,"geometry_dates.csv",[dict(area=r["area"],day=r["day"],platform=r["sensor"],method=m,mae=s["mae"])
                                       for r in geo for m,s in r["scores"].items()])
    write_csv(out,"airborne_phases.csv",airborne)
    write_csv(out,"switch_input_only_diagnostic.csv",diagnostic)
    write_csv(out,"confirmation_eligibility.csv",feasibility(root))
    write_json(out/"REPLAY.json",dict(methods=METHODS, freeze_sha256=digest(freeze), scored_sha256=digest(f),
        panels=dict(same=dict(Counter(r["area"] for r in same)), switch=dict(Counter(r["area"] for r in switch)),
                    excluded=data["omitted_intervals"], n_quadrants=48,n_30m_pixel_dates=189081,n_90m_cell_intervals=16949),
        benchmarks=comparisons, ablations=ablations, airborne=field_summary, support_count=footprint_n,
        support_max_error=footprint_max, diagnostic_rank_correlations=diagnostics, historical=old["historical_models"],
        selection_headroom=load(root/L8/"TWO_LANDSAT_PLATFORMS_MATCHED_PAN_PRODUCTS.json")["diagnostic_gain_limit_for_recombining_existing_geometry_methods"]))
    for k, v in comparisons.items():
        print(k,v["method_count"],[(n,round(x["comparator_mean"],8),x["wins"],
            [round(x["region_low"],8),round(x["region_high"],8)]) for n,x in v["contrasts"].items()])
    print("Source-only diagnostic",diagnostics)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True,help="Study source-tree root")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    run(args.root,args.out)