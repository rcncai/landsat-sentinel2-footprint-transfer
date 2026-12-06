"""Evaluate real NIRv changes under dated Landsat/Sentinel product switches."""

from datetime import date
import json
from statistics import fmean
from unittest.mock import patch

import numpy as np

import hls_v6_area_external as study
import hls_v6_blend_area_footprint as area
import hls_v6_blend_external as route
from hls_v5_bandpass import ndvi
from hls_v6_area_residual_headroom import recorded_arrays
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import RESULTS, write_json
from hls_v5_products import checksum


OUT=RESULTS/"PAN_AREA_NIRV_INTERVALS.json"
PROTOCOL=RESULTS/"PAN_AREA_NIRV_INTERVAL_PROTOCOL.md"
COLUMNS=("L30_reference","official","frozen_area","strongest_area")
METHODS=COLUMNS[1:]
MAXIMUM_GAP=60
PIXELS_PER_90M_CELL=6


def nirv(pair):
    return ndvi(*pair.T)*pair[:,1]


def pixel_source(case, row, geometry):
    observed=[]
    scope=[]
    prepare=area.prepare_transfer

    def preserve(*args):
        result = prepare(*args)
        scope.append(result)
        return result

    with patch.object(area,"prepare_transfer",preserve):
        for block,mask,estimates,reference in recorded_arrays(case,row,geometry):
            ordinary=scope[0][0][mask]
            values=np.column_stack(tuple(nirv(x) for x in
                                         (reference,ordinary,estimates[area.AREA_NO_WARP],estimates[area.AREA_MEASURED])))
            if not np.isfinite(values).all():
                raise ValueError("A real held-out value did not survive the original dated application")
            shape,frame,crs=scope[0][2]
            yy,xx=np.where(mask)
            x,y=frame*(xx+.5,yy+.5)
            col=np.floor(x/30).astype(np.int64)
            line=np.floor(y/30).astype(np.int64)
            observed.append((col,line,values))
    coord=np.concatenate([np.column_stack(part[:2]) for part in observed])
    key=coord[:,0]*1_000_000+coord[:,1]
    if len(set(key))!=len(key):
        raise ValueError("Overlapping validation blocks produced a repeated date pixel")
    selected=np.argsort(key)
    return {"day":row["day"],"area":row["area"],"crs":crs.to_wkt(),"epsg":crs.to_epsg(),
            "keys":key[selected],"coordinates":coord[selected],"values":np.concatenate([x[2] for x in observed])[selected]}


def aggregate_intersection(first,second):
    if first["crs"]!=second["crs"] and not same_projected_mapping(first["crs"],second["crs"]):
        raise ValueError("Temporally compared pixels must be on a common original MGRS grid")
    _,a,b=np.intersect1d(first["keys"],second["keys"],assume_unique=True,return_indices=True)
    x,y=(first["coordinates"][a]//3).T
    _, group=np.unique(x*1_000_000+y,return_inverse=True)
    counts=np.bincount(group)
    keep=counts>=PIXELS_PER_90M_CELL
    def columns(observation, subset):
        sums=np.column_stack([np.bincount(group, weights=series) for series in observation["values"][subset].T])
        return sums[keep]/counts[keep,None]
    return columns(first,a),columns(second,b),int(counts[keep].sum())


def values_change(pred,truth):
    return {"mae":float(np.mean(abs(pred-truth))),
            "direction_disagreement_fraction":float(np.mean(np.sign(pred)!=np.sign(truth)))}


def score(before,after):
    a,b,count=aggregate_intersection(before,after)
    if len(a)==0:
        return None
    truth=b[:,0]-a[:,0]
    effects={}
    for i,k in enumerate(METHODS,1):
        both=b[:,i]-a[:,i]
        mixed=np.r_[b[:,i]-a[:,0],b[:,0]-a[:,i]]
        reference=np.tile(truth,2)
        effects[k]={"both_dates_sentinel":values_change(both,truth),"one_date_sentinel":values_change(mixed,reference)}
    return {"dates":[before["day"],after["day"]],"gap_days":(date.fromisoformat(after["day"])-date.fromisoformat(before["day"])).days,
            "area":before["area"],"n_shared_90m_cells":len(a),"n_shared_30m_pixels":count,
            "true_change_l30_med_abs":float(np.median(abs(truth))),"effects":effects}


def averages(rows):
    if not rows:
        return {"intervals":0}
    output={}
    for key in METHODS:
        output[key]={c:{m:fmean(r["effects"][key][c][m] for r in rows)
                        for m in ("mae","direction_disagreement_fraction")}
                     for c in ("both_dates_sentinel","one_date_sentinel")}
    return {"intervals":len(rows),"matched_90m_cell_intervals":sum(x["n_shared_90m_cells"] for x in rows),
            "equal_time_interval_scores":output}


def summarize_all(available):
    pairs=[]
    excluded_projection=[]
    for region, values in available.items():
        ordered=sorted(values,key=lambda r:r["day"])
        for a,b in zip(ordered,ordered[1:]):
            d1,d2=(date.fromisoformat(q["day"]) for q in (a,b))
            if d1.year!=d2.year or (d2-d1).days>MAXIMUM_GAP:
                continue
            if a["crs"]!=b["crs"] and not same_projected_mapping(a["crs"],b["crs"]):
                excluded_projection.append({"area":region,"dates":[a["day"],b["day"]],"epsg":[a["epsg"],b["epsg"]]})
                continue
            result=score(a,b)
            if result is not None:
                pairs.append(result)
    nonoverlap=[]
    used=set()
    for item in sorted(pairs,key=lambda v:(v["gap_days"],v["dates"],v["area"])):
        keys={(item["area"], day) for day in item["dates"]}
        if not keys&used:
            used.update(keys)
            nonoverlap.append(item)
    return pairs,nonoverlap,excluded_projection


def run():
    outcome=json.loads(study.OUT.read_bytes())
    with study.alternate_paths():
        _,datasets,geometry=route.cases()
    intervals={name:[] for name in outcome["regions"]}
    for row in outcome["all_frozen_dates"]:
        if not row["overlap_folds"]:
            continue
        key=row["site"],row["day"]
        intervals[row["area"]].append(pixel_source(datasets[key],row,geometry["measured"][":".join(key)]))
    all_dates,disjoint,projection=summarize_all(intervals)
    report={"reference":"actual repeated held-out HLS L30, not independent field truth",
            "paired_protocol_sha256":checksum(PROTOCOL),"earlier_frozen_study_sha256":outcome["freeze_sha256"],
            "all_calendar_adjacent_pairs":averages(all_dates),"disjoint_pairs":averages(disjoint),
            "by_area":{"all_pairs":{r:averages([v for v in all_dates if v["area"]==r]) for r in intervals},
                       "disjoint":{r:averages([v for v in disjoint if v["area"]==r]) for r in intervals}},
            "all_pair_observations":all_dates,"date_pairs_with_incompatible_original_utm_grids":projection,
            "disjoint_source_keys":[[r["area"],*r["dates"]] for r in disjoint]}
    write_json(OUT, report)
    print(report["all_calendar_adjacent_pairs"],report["disjoint_pairs"],flush=True)


if __name__=="__main__":
    run()


