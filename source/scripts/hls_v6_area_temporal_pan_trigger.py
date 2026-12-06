"""Use the previously fixed PAN discrepancy threshold at interval endpoints."""

import json
from statistics import fmean

import numpy as np

import hls_v6_area_pan_common_gain as common
import hls_v6_area_pan_scope as scope
import hls_v6_area_pan_sparse as pan
import hls_v6_area_temporal_headroom as evidence
import hls_v6_blend_area_footprint as base
from hls_v6_inputs import RESULTS, write_json


OUT = RESULTS / "PAN_AREA_TEMPORAL_RADIOMETRIC_TRIGGER.json"
CANDIDATES = (common.RAW, common.VISIBLE)


def transfer(case, row, setup, expected, original):
    _,_,grid,_,_,valid,*_ = base.prepare_transfer(case,setup["directions"])
    y,x = np.indices(grid[0])
    q = 2*(y>=grid[0][0]//2)+(x>=grid[0][1]//2)
    folds = iter(row["overlap_folds"])
    store = {k:np.full((*grid[0],2),np.nan) for k in CANDIDATES}

    def collect(outputs, observation, donor, error, weight, grouping, shape):
        fold = next(folds)
        mask=(q==fold["quadrant"])&valid
        models=common.extend(outputs,observation,donor,error,weight,grouping,shape)
        for name in CANDIDATES:
            store[name][mask]=models[name]
        return models

    observed = pan.inspect(case,row,setup["directions"],setup["pan"],setup["green"],additional_predictions=collect)
    for fold in observed["overlap_folds"]:
        proof = next(r for r in expected["folds"] if r["quadrant"]==fold["quadrant"])
        left = fold["limited_donor_scores"]["32"][common.RAW]["nir_mae"]
        right = proof["scores"][common.RAW]["nir_mae"]
        np.testing.assert_allclose(left,right,rtol=0,atol=1e-12)
    emitted = {}
    indices=tuple(original["indices"].T)
    for name, raster in store.items():
        result=original["bands"].copy()
        result[:,2,:]=raster[indices]
        if not np.isfinite(result).all():
            raise ValueError("A brightness correction changed the receiver mask")
        emitted[name]=original|{"bands":result}
    return emitted


def run():
    diagnostic=json.loads(evidence.OUT.read_bytes())
    observed=json.loads(scope.OUT.read_bytes())
    threshold=observed["prior_hls_nominal_relative_difference"]
    large={(r["area"],r["day"]):r for r in observed["rows"] if r["relative_discrepancy_scope_indicator"]>threshold}
    relevant=[r for r in diagnostic["chronological_intervals"] if any((r["area"],d) in large for d in r["dates"])]
    required={(r["area"],d) for r in relevant for d in r["dates"]}
    photos={}
    for _,_,cases,geom,rows in evidence.panels():
        for r in rows:
            key=r["area"],r["day"]
            if key not in required:
                continue
            source=r["site"],r["day"]
            tag=":".join(source)
            data=evidence.scene(cases[source],r,geom["measured"][tag])
            versions={}
            if key in large:
                setup={"directions":geom["measured"][tag],"pan":geom["source_crops"][tag],"green":geom["green"][tag]}
                versions=transfer(cases[source],r,setup,large[key],data)
            photos[key]=data,versions
    records=[]
    for r in diagnostic["chronological_intervals"]:
        key_a,key_b=[(r["area"],d) for d in r["dates"]]
        scores={k:r["estimates"]["frozen_area"] for k in CANDIDATES}
        included=key_a in large or key_b in large
        if included:
            a,va=photos[key_a]
            b,vb=photos[key_b]
            for name in CANDIDATES:
                dated=evidence.aggregate(va.get(name,a),vb.get(name,b))
                stats=evidence.change_errors(a,b,dated)
                if stats["matched_90m_cells"]!=r["matched_90m_cells"]:
                    raise ValueError("The brightness trigger altered 90 m geometric support")
                scores[name]=stats["estimates"]["frozen_area"]
        records.append({k:r[k] for k in ("area","dates","matched_90m_cells","gap_days")}
                       | {"triggered":included,"official":r["estimates"]["official"],
                          "area_before_extra_gain":r["estimates"]["frozen_area"],**scores})
    independent={tuple(k) for k in diagnostic["disjoint_keys"]}
    disjoint=[r for r in records if (r["area"],*r["dates"]) in independent]
    summary={}
    for group,rows in (("disjoint_all",disjoint),("disjoint_only_triggered",[r for r in disjoint if r["triggered"]])):
        summary[group]={"intervals":len(rows),
            "metrics":{name:{k:fmean(r[name][k] for r in rows) for k in ("mae","direction_disagreement_fraction")}
                       | {"wins_vs_official":sum(r[name]["mae"]<r["official"]["mae"] for r in rows)}
                       for name in ("official","area_before_extra_gain",*CANDIDATES)}}
    report={"scope":"all qualification thresholds and PAN gains inherited from the disclosed development panel",
            "pan_gate_relative_min":threshold,"triggered_endpoints":[list(key) for key in sorted(large)],
            "comparisons":records,"summary":summary}
    write_json(OUT,report)
    print(summary,flush=True)


if __name__=="__main__":
    run()
