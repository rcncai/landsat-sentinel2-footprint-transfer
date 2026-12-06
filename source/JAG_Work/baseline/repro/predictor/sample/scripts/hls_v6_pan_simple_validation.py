"""Prospectively verify direct native-band PAN transfer on two new regions."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json

import numpy as np

import hls_v6_pan_geographic_validation as study
import hls_v6_pan_sparse_transfer as transfer
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_panel_screen import regional_selection


NORTH = RESULTS/"PAN_NORTH_HLS_GEOMETRY_SCREEN.json"
PROTOCOL = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_PROTOCOL.md"
REGISTRATION = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_FREEZE.json"
OUT = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_RESULTS.json"
EXT = R6/"pan_simple_geographic_validation"
HLS = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_HLS_INPUTS.json"
PAN = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_PAN_INPUTS.json"
ALIGNMENT = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_ORIGINAL_ALIGNMENTS.json"
REPAIR = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_SOURCE_RECOVERY.json"
MAPS = RESULTS/"pan_simple_geographic_product_maps"
OPERATION = "pan_without_original_B8A_conservation"
GROUPS = {"lower_rhone":("31tfj",),"low_countries":("31ues","31ufs")}


@contextmanager
def select_direct_native_product():
    original = transfer.displacement_prior

    def physical(movement, grid, optical, camera, item, bands, pair):
        measured = original(movement,grid,optical,camera,item,bands,pair)
        if isinstance(movement,np.ndarray) and bands[1][1][1].a == 10 and pair[1][1][1].a == 20:
            chosen = original(movement,grid,optical,camera,item,pair,pair)
            return np.where(np.isfinite(measured),chosen,np.nan)
        return measured

    transfer.displacement_prior=physical
    try:
        yield
    finally:
        transfer.displacement_prior=original


def assessed(r, directions, published, guarded=True, *, product_dir=None, main_method=None):
    outcomes=transfer.assess(r,directions,published,guarded=True)
    if product_dir is None or not outcomes["folds"]:
        return outcomes
    if main_method!=OPERATION:
        raise ValueError("Output implementation requires the selected new pipeline")
    with select_direct_native_product():
        generated=transfer.assess(r,directions,published,guarded=False,product_dir=product_dir,main_method=transfer.PROPOSED)
    if [(x["quadrant"],x["n"]) for x in outcomes["folds"]] != [(x["quadrant"],x["n"]) for x in generated["folds"]]:
        raise ValueError("Measured product uses different receiver coordinates")
    for a,b in zip(outcomes["folds"],generated["folds"],strict=True):
        for k,v in a["metrics"][OPERATION].items():
            if abs(v-b["metrics"][transfer.PROPOSED][k])>1e-10:
                raise ValueError(f"Direct native product does not reproduce scored output at {k}")
    return outcomes | {"application_product":generated["application_product"]}


@contextmanager
def settings():
    routes={"HLS_INPUTS":HLS,"SOURCE_REPAIR":REPAIR,"PAN_INPUTS":PAN,"OBSERVATIONS":ALIGNMENT,
            "REGISTRATION":REGISTRATION,"PROTOCOL":PROTOCOL,"EXT":EXT,"OUT":OUT,"MAPS":MAPS,"assess":assessed}
    before={k:getattr(study,k) for k in routes}
    for k,v in routes.items():
        setattr(study,k,v)
    try:
        yield
    finally:
        for k,v in before.items():
            setattr(study,k,v)


def freeze():
    if REGISTRATION.is_file() or any(p.is_file() for p in EXT.rglob("*")):
        raise FileExistsError("The new region panel must have unopened optical measurements")
    known=json.loads(study.OUT.read_bytes())
    observations=known["paired_summary"]
    scores=observations["mean_date_scores"]
    candidate=scores[OPERATION]["ndvi_mae"]
    if scores["official"]["ndvi_mae"]-candidate<.004 or candidate>=min(v["ndvi_mae"] for k,v in scores.items() if k!=OPERATION):
        raise ValueError("No development support for the physically simpler candidate")
    for r in known["sites"].values():
        s=r["mean_date_scores"]
        if s["unshifted_native_pooled"]["ndvi_mae"]<=s[OPERATION]["ndvi_mae"]:
            raise ValueError("No consistent real increment from using the measured PAN direction")
    panel=json.loads(NORTH.read_bytes())
    rows=panel["all_geometry_checks"]["upper_rhine_basin"]
    sites, region, counts={}, {}, {}
    for area,names in GROUPS.items():
        selected=regional_selection([r for r in rows if r["area"].startswith(names)])
        counts[area]=len(selected)
        if len(selected)<10:
            raise ValueError("Too few dates from an unseen area have metadata and measured angular support")
        for row in selected:
            sites.setdefault(row["area"],[]).append(row)
            region[row["area"]]=area
    r3=json.loads(study.REGISTRATION.read_bytes())
    exact_paths={**r3["script_and_protocol_sha256"]}
    for f in (PathForScript,PROTOCOL,NORTH,study.OUT,study.REGISTRATION,RESULTS/"NIR_SCALE_VALIDATION_DEVELOPMENT.json",
              RESULTS/"PAN_RED_OBSERVATION_HEADROOM.json"):
        exact_paths[f.relative_to(ROOT).as_posix()]=checksum(f)
    payload={"state":"blind_before_unseen_optical_measurements","time_utc":datetime.now(timezone.utc).isoformat(),
             "operation":OPERATION,"sites":sites,"group_by_site":region,"centers":{k:panel["coordinates"][k] for k in sites},
             "compare_equal_information":[k for k in scores if k not in {"official","published_red",OPERATION}],
             "min_dates_per_region":5,"ndvi_gain_over_official":.004,"donor_budget":32,
             "script_and_protocol_sha256":exact_paths,"source_metadata_sha256":{p:h for p,h in panel["source_metadata_sha256"].items()
             if any(p.endswith(f"_{k}.json") for k in sites)}}
    write_json(REGISTRATION,payload)
    print("frozen",counts,checksum(REGISTRATION),flush=True)


PathForScript=ROOT/"scripts/hls_v6_pan_simple_validation.py"


if __name__=="__main__":
    actions={"collect-pan":study.collect_pan,"collect-hls":study.collect_hls,"align":study.align,"score":study.score}
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze",*actions))
    phase=cli.parse_args().action
    if phase=="freeze":
        freeze()
    else:
        with settings():
            actions[phase]()
