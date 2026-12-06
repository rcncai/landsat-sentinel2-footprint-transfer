"""Evaluate local geometry on the exact earlier true NIRv change intervals."""

import json
from unittest.mock import patch

import numpy as np

import hls_v6_area_external as registered
import hls_v6_area_pan_common_gain as brightness
import hls_v6_area_swir_geometry_weights as local
import hls_v6_area_temporal_headroom as archive
import hls_v6_area_temporal_products as prior
import hls_v6_blend_area_footprint as area
import hls_v6_paired_native_statistics as stats
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import asset


OUT = RESULTS / "PAN_AREA_LOCAL_GEOMETRY_TEMPORAL.json"
MODELS = ("official","frozen_area","area_equal_average",local.GEOMETRY_HALF,local.ORDINARY,local.PHYSICAL)
METRICS = ("mae","direction_disagreement_fraction")


def scene(case,row,directions):
    official = np.stack([asset(case["layers"],"s",band)[0]*.0001 for band in ("B04","B8A")],axis=-1)
    records = []
    for _, receiver, truth, frame, quantities, _ in local.observed_products(case,row,directions):
        y,x = np.where(receiver)
        e,n = frame[1]*(x+.5,y+.5)
        cells = np.column_stack((np.floor(e/30.).astype(np.int64),np.floor(n/30.).astype(np.int64)))
        values = np.stack((truth,official[receiver],quantities[area.AREA_NO_WARP],quantities[local.NEUTRAL],
                           quantities[local.GEOMETRY_HALF],quantities[local.ORDINARY],quantities[local.PHYSICAL]),axis=1)
        records.append((cells,values))
    cells, bands = (np.concatenate([row[i] for row in records]) for i in range(2))
    key = cells[:,0]*1_000_000+cells[:,1]
    if len(key)!=len(np.unique(key)):
        raise ValueError("A scene contains duplicate 30 m coordinates")
    return {"keys":key,"xy":cells,"bands":bands,"crs":frame[2].to_wkt(),
            "area":row["area"],"day":row["day"],"native_wrs_epsg":case["wrs"]["native_wrs_epsg"],
            "native_wrs_transform":case["wrs"]["native_wrs_transform"],
            "platforms":[case["landsat_platform"],case["sentinel_platform"]]}


def summarize(records):
    results = {}
    for which in ("both_sentinel_endpoints","equal_sensor_switch_direction"):
        days = [{"area":r["area"],"scores":r["product_scores"][which]} for r in records]
        with patch.multiple(stats,CANDIDATE=local.PHYSICAL,METRICS=METRICS):
            results[which] = stats.robust_summary(days)
    return results


def run():
    source = json.loads(archive.OUT.read_bytes())
    scheduled = [tuple(v) for v in source["disjoint_keys"]]
    wanted = {(a,d) for a,d1,d2 in scheduled for d in (d1,d2)}
    historic_records = {(r["area"],*r["dates"]):r for r in source["chronological_intervals"]}
    old_actions = {(r["area"],*r["dates"]):r["scores"] for r in json.loads(prior.OUTPUT.read_bytes())["interval_score_table"]}
    observations, digests = {}, {}
    for panel,digest,available,geom,rows in archive.panels():
        for row in rows:
            tag = row["area"],row["day"]
            if tag in wanted:
                scene_id = row["site"],row["day"]
                observations[tag] = scene(available[scene_id],row,geom["measured"][":".join(scene_id)])
        digests[panel] = digest
        print(panel,len(observations),flush=True)
    if set(observations)!=wanted:
        raise ValueError("The exact earlier independent dates were not recovered")
    results = []
    for key in scheduled:
        a,b,c = key
        first, second = (observations[a,d] for d in (b,c))
        cells = archive.aggregate(first,second)
        with patch.object(archive,"METHODS",MODELS):
            score = archive.change_errors(first,second,cells)
        reference = historic_records[key]
        for label in ("matched_90m_cells","matched_30m_pixels","gap_days"):
            if score[label]!=reference[label]:
                raise ValueError("Temporal geometry changed the declared support")
        for method in MODELS[:3]:
            registered.recompare(reference["estimates"][method],score["estimates"][method])
        both = {m:{k:v[k] for k in METRICS} for m,v in score["estimates"].items()}
        both["prior_pan_brightness_when_triggered"] = old_actions[key][brightness.RAW]
        switch = {m:v["equal_sensor_switch_direction"] for m,v in score["estimates"].items()}
        results.append(score | {"product_scores":{"both_sentinel_endpoints":both,"equal_sensor_switch_direction":switch}})
    study = summarize(results)
    write_json(OUT, {"scope":"actual earlier 90 m change intervals and Landsat endpoint reference; retrospective",
                     "original_registration_sha256_by_panel":digests, "scored_intervals":results,
                     "same_38_actual_days":len(wanted)==38,"paired":study})
    for model,table in study.items():
        print(model,table["n_dates"],table["mean_date_scores"],
              table["contrasts_to_primary_method"]["area_equal_average"]["mae"],flush=True)


if __name__=="__main__":
    run()
