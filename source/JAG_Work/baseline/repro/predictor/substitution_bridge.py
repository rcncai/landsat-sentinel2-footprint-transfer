"""Recompute the bridge and validate the common-support substitution identity."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from replay import METHODS, average_dates, digest, load, write_csv, write_json

SHORT = ("HLS", "A", "B", "G15", "G1", "G2", "R")
STAGES = (
    ("same_day_12", "12 paired dates, original 30 m support", "equal dates, quadrants and pixels within each quadrant"),
    ("same_day_anchor_11", "11 substitution anchors, original 30 m support", "equal dates, quadrants and pixels within each quadrant"),
    ("joint_quadrant_30", "eligible common 30 m pixels in 90 m cells", "equal dates, represented quadrants and pixels within each quadrant"),
    ("joint_cell_30", "same common 30 m pixels, equal-cell weights", "equal intervals and cells, then equal eligible pixels in each cell"),
    ("anchor_90", "anchor NIRv over those 90 m cells", "equal intervals and cells, mean before absolute value"),
    ("substitution_90", "single-endpoint substitution over the same cells", "equal intervals and cells, mean before absolute value"),
)


def quadrant_mean(v, q):
    return np.mean([v[q == j].mean(axis=0) for j in np.unique(q)], axis=0)


def run(array_dir, scores_file, out):
    out.mkdir(exist_ok=True, parents=True)
    ref = load(scores_file)
    frozen_same = {(r["area"], r["day"]): r for r in average_dates(ref["dates"])}
    frozen_int = {(r["area"], r["sentinel_day"]): r for r in ref["intervals"]}
    measurements = {stage: [] for stage, _, _ in STAGES}
    identities = []
    tolerance = 32*np.finfo(np.float64).eps
    for (area, day), same in sorted(frozen_same.items()):
        p = array_dir/f"{area}_{day}.npz"
        with np.load(p) as d:
            e = d["value_30m"][:, 1:]-d["value_30m"][:, :1]
            part = d["quadrant"]
            obs_day = quadrant_mean(abs(e), part)
            np.testing.assert_allclose(obs_day, [same["scores"][METHODS[k]]["nirv_mae"] for k in SHORT],
                                       atol=1e-12, rtol=0)
            assert len(part) == same["pixels"]
            measurements["same_day_12"].append((obs_day,len(e),0))
            if (area, day) not in frozen_int:
                continue
            measurements["same_day_anchor_11"].append((obs_day,len(e),0))
            frozen = frozen_int[area,day]
            assert len(d["cell_counts"]) == frozen["n_90m_cells"]
            assert d["cell_counts"].sum() == frozen["n_30m_pixels"]
            key = d["keys"]
            sort_idx = np.argsort(key)
            idx = sort_idx[np.searchsorted(key[sort_idx], d["common_keys"])]
            np.testing.assert_array_equal(key[idx], d["common_keys"])
            n = d["cell_counts"]
            iy = d["cell_group"]
            np.testing.assert_array_equal(np.bincount(iy), n)
            assert np.min(n) >= int(d["threshold"]) == 6
            common = d["value_30m"][idx]
            abs_common = np.abs(e[idx])
            means = np.column_stack([np.bincount(iy, weights=c)/n for c in common.T])
            np.testing.assert_allclose(means,d["anchor_90m"],atol=tolerance,rtol=0)
            weight = 1./n[iy]
            diagnostic_quad = quadrant_mean(abs_common, part[idx])
            common30 = (weight[:,None]*abs_common).sum(axis=0)/len(n)
            anchor = d["anchor_90m"]
            anchor_residual = anchor[:,1:]-anchor[:,:1]
            other = d["other_90m"][:,None]
            is_late = bool(d["late_anchor"])
            chron_sign = 1 if is_late else -1
            exp_change = chron_sign*(anchor[:,1:]-other)
            ls_change = chron_sign*(anchor[:,:1]-other)
            change_residual = exp_change-ls_change
            diff = np.max(np.abs(change_residual-chron_sign*anchor_residual),axis=0)
            assert diff.max() <= tolerance
            np.testing.assert_allclose(change_residual,d["switch_residual"],rtol=0,atol=tolerance)
            directional = (np.sign(exp_change)!=np.sign(ls_change)).mean(axis=0)
            switch_mae = abs(change_residual).mean(axis=0)
            for i,k in enumerate(SHORT):
                original = frozen["scores"][METHODS[k]]
                np.testing.assert_allclose([switch_mae[i], directional[i]],
                   [original["mae"], original["direction_disagreement_fraction"]], atol=1e-12, rtol=0)
                identities.append({"area":area,"anchor":day,"start":frozen["dates"][0],"end":frozen["dates"][1],
                                   "method":k,"sign":chron_sign,"n_90m_cells":len(n),"n_30m_pixels":len(idx),
                                   "max_abs_difference":diff[i],"tolerance":tolerance,"substitution_mae":switch_mae[i],
                                   "direction_disagreement_fraction":directional[i],"predictor_array_sha256":digest(p)})
            for name, statistic, cells in (("joint_quadrant_30", diagnostic_quad, len(n)),
                                          ("joint_cell_30", common30, len(n)),
                                          ("anchor_90", abs(anchor_residual).mean(axis=0),len(n)),
                                          ("substitution_90",switch_mae,len(n))):
                measurements[name].append((statistic,len(idx),cells))
    bridge = []
    for identifier, label, weights in STAGES:
        rows = measurements[identifier]
        stats = np.mean([a for a, _, _ in rows],axis=0)
        bridge.append({"id":identifier,"stage":label,"weights":weights,"n_dates_or_intervals":len(rows),
                       "n_30m_observations":sum(p for _,p,_ in rows),"n_90m_cells":sum(p for _,_,p in rows),
                       **dict(zip(SHORT,stats.tolist(),strict=True))})
    np.testing.assert_allclose([bridge[-1][k] for k in SHORT], [bridge[-2][k] for k in SHORT],
                               atol=tolerance,rtol=0)
    assert len(identities)==len(SHORT)*11
    write_csv(out,"SUBSTITUTION_BRIDGE.csv",bridge)
    write_csv(out,"SUBSTITUTION_IDENTITY_BY_INTERVAL.csv",identities)
    write_json(out/"P0_SUBSTITUTION_RECEIPT.json",{"n_intervals":11,"float_dtype":"float64","tolerance":tolerance,
      "max_absolute_error":max(row["max_abs_difference"] for row in identities),
      "method_maxima":{k:max(r["max_abs_difference"] for r in identities if r["method"]==k) for k in SHORT},
      "original_score_sha256":digest(scores_file),"matched_cells_total":bridge[-1]["n_90m_cells"],
      "paired_30m_pixels_total":bridge[-1]["n_30m_observations"],"bridge_rows":bridge})
    for row in bridge:
        print(row["id"],row["n_dates_or_intervals"],row["n_30m_observations"],row["n_90m_cells"],
              " ".join(f"{k}={row[k]:.8f}" for k in SHORT),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("arrays","scores","out"):
        p.add_argument("--"+n, type=Path, required=True)
    a=p.parse_args()
    run(a.arrays,a.scores,a.out)