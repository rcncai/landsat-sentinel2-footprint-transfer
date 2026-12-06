"""Replay the independent relief result from paired statistics or all original inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio

from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read
from hls_v6_inputs import ROOT, write_json
from hls_v6_landsat8_c1_prospective_trial import PRIOR
import hls_v6_relief_blind_inputs as inputs
import hls_v6_relief_prospective_trial as trial
from scientific_replay import compare_scientific_result, verify_source


AUDIT = inputs.BASE/"INDEPENDENT_RELIEF_RESULT_REPLAY.json"
DATE_TABLE = inputs.BASE/"RELIEF_DATE_LEVEL_CONTRASTS.csv"


def scientific(left,right):
    compare_scientific_result(".json",json.dumps(left,allow_nan=False).encode(),json.dumps(right,allow_nan=False).encode())


def map_audit(result,plan):
    findings = []
    for sample in result["actual_product_examples"]:
        a,d = sample["area"],sample["day"]
        report = next(r for r in result["dates"] if (r["area"],r["day"])==(a,d))
        folds = report["overlap_folds"]
        mirror = sample["raster"]
        path = ROOT/mirror["path"]
        verify_source(path,mirror["sha256"])
        with rasterio.open(path) as source:
            names = source.descriptions
            raw = source.read(masked=True).astype(float).filled(np.nan)
        by_band = dict(zip(names,raw,strict=True))
        observed = by_band["L30 reference narrow NIR"]
        available = np.isfinite(observed)
        counts = np.asarray([r["n"] for r in folds])
        if counts.sum()!=available.sum():
            raise AssertionError("The original map contains a different evaluation footprint")
        method_error = {}
        for key in (plan["baseline_official"],plan["candidate"]):
            output = by_band[f"{key} narrow NIR"]
            proof = float(np.mean(abs(output[available]-observed[available])))
            recorded = [r["limited_donor_scores"]["32"][key]["nir_mae"] for r in folds]
            np.testing.assert_allclose(proof,np.average(recorded,weights=counts),rtol=0.,atol=1e-11)
            method_error[key] = proof
        findings.append({"area":a,"day":d,"source_sha256":mirror["sha256"],"n":int(available.sum()),"computed_map_nir_mae":method_error})
    return findings


def table(all_dates,steep,result,plan):
    exported = []
    for kind, rows in (("all_same_day",all_dates),("prespecified_steep_same_day",steep)):
        summary = result[kind]
        for row in PRIOR.scorer.rules.table(rows):
            for measure in PRIOR.scorer.MEASURES:
                best = summary["strongest_per_metric"][measure]
                measurements = row["scores"]
                r = {"region":row["area"],"date":row["day"],"population":kind,"metric":measure,"strongest_registered_method":best,
                     "official_mae":measurements[plan["baseline_official"]][measure],"candidate_mae":measurements[plan["candidate"]][measure],
                     "strongest_mae":measurements[best][measure]}
                exported.append(r | {"candidate_gain_over_strongest":r["strongest_mae"]-r["candidate_mae"]})
    with DATE_TABLE.open("w",encoding="utf-8",newline="") as f:
        output = csv.DictWriter(f,fieldnames=tuple(exported[0]))
        output.writeheader()
        output.writerows(exported)


def run(full):
    result,plan = read(trial.RESULT),read(inputs.PLAN)
    verify_source(inputs.PLAN,result["freeze_sha256"])
    verify_source(inputs.NUMERICAL,result["numeric_inputs_sha256"])
    scoped = [row | {"overlap_folds":selected} for row in result["dates"] if (selected:=trial.subset(row["overlap_folds"]))]
    scientific(result["all_same_day"],PRIOR.scorer.summarize(result["dates"],plan))
    scientific(result["prespecified_steep_same_day"],PRIOR.scorer.summarize(scoped,plan))
    scientific(result["actual_nirv_switch"],PRIOR.temporal.summary(result["intervals"],plan))
    maps = map_audit(result,plan)
    if full:
        scientific(result,trial.score(write=False))
    table(result["dates"],scoped,result,plan)
    audit = {"source_sha256":checksum(trial.RESULT),"script_sha256":checksum(Path(__file__)),
             "freeze_sha256":checksum(inputs.PLAN),"n_registered_raw_assets":read(inputs.NUMERICAL)["n_unique_scoring_assets_hashed"],
             "same_day_ablations_recomputed":True,"predeclared_steep_ablations_recomputed":True,"actual_switch_changes_recomputed":True,
             "all_source_rasters_replayed":full,"source_map_recomputations":maps,"per_date_table_sha256":checksum(DATE_TABLE)}
    write_json(AUDIT,audit)
    print("Verified independent product maps, date and switch summaries, full raw replay",full,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full",action="store_true")
    run(cli.parse_args().full)
