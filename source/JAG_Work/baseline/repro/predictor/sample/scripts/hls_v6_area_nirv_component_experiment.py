"""Separate the NIRv ratio and NIR amplitude during a dated sensor switch."""

from collections import defaultdict
import json
from statistics import fmean

import numpy as np
from scipy import ndimage

import hls_v6_area_nirv_intervals as application
import hls_v6_area_temporal_headroom as evidence
import hls_v6_blend_area_footprint as footprint
import hls_v6_blend_product as fitting
from hls_v5_bandpass import ndvi
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import RESULTS, write_json


OUT = RESULTS / "PAN_AREA_NIRV_TEMPORAL_COMPONENT_TEST.json"
METRICS = ("mae", "direction_disagreement_fraction")


def detached(case, row, shifts):
    g = evidence.scene(case, row, shifts)
    raw, truth, grid, _, _, valid, geometry, atm, native, *_ = footprint.prepare_transfer(case, shifts)
    shape = grid[0]
    yi, xi = np.indices(shape)
    q = 2*(yi >= shape[0]//2)+(xi >= shape[1]//2)
    physical = np.empty(shape, dtype=float)
    atmosphere = np.empty(shape, dtype=float)
    for i, (_, _, broad, alternate) in enumerate(geometry):
        mask = q // 2 == i
        physical[mask] = .5 * (native[..., 1][mask] + broad[..., 1][mask])
        atmosphere[mask] = .5 * (atm[..., 1][mask] + alternate[..., 1][mask])
    geometry = np.column_stack((raw[..., 1].ravel(), physical.ravel(), atmosphere.ravel()))
    return g | {"grid": grid, "valid": valid, "q": q, "fields": geometry.reshape((*shape, 3)),
                "nir_reference": truth[..., 1]}


def matched_cells(a, b):
    if a["crs"] != b["crs"] and not same_projected_mapping(a["crs"], b["crs"]):
        return None
    _, aa, bb = np.intersect1d(a["keys"], b["keys"], assume_unique=True, return_indices=True)
    x, y = (a["xy"][aa] // 3).T
    _, labels = np.unique(x * 1_000_000 + y, return_inverse=True)
    counts = np.bincount(labels)
    if not np.any(counts >= application.PIXELS_PER_90M_CELL):
        return None
    return aa, bb, labels, counts


def robust_physical_mix(delta_alt, residual):
    """Share one atmosphere mixing coefficient between the two dates."""
    scale = .01
    value = 0.
    for _ in range(4):
        weight = np.minimum(1., scale / np.maximum(abs(residual - value*delta_alt), 1e-8))
        numerator = np.sum(weight * delta_alt * residual)
        denominator = max(1e-12, np.sum(weight * delta_alt**2))
        value = float(np.clip(numerator / denominator, 0., 1.))
    return value


def change_calibration(a, b, idx_a, idx_b, initial_change):
    recommended = initial_change.copy()
    offset_control = initial_change.copy()
    active = np.zeros(len(initial_change), dtype=bool)
    fits = []
    if a["grid"][:2] != b["grid"][:2]:
        return recommended, offset_control, fits, active
    qi = a["q"][idx_a]
    if not np.array_equal(qi,b["q"][idx_b]):
        return recommended, offset_control, fits, active
    common = a["valid"] & b["valid"]
    for q in range(4):
        present = qi == q
        if not present.any():
            continue
        outside = ndimage.distance_transform_edt(a["q"] != q, sampling=30.) >= 600.
        candidate = fitting.thin(common & outside, 8)
        finite = np.isfinite(a["fields"][candidate] + b["fields"][candidate]).all(axis=1)
        candidate = tuple(v[finite] for v in candidate)
        if len(candidate[0]) < 32:
            continue
        selection = fitting.space_filling_indices(candidate,32)
        ties = tuple(v[selection] for v in candidate)
        physical_change, atmos_change = (b["fields"][ties]-a["fields"][ties])[:, 1:].T
        remaining = (b["nir_reference"][ties] - a["nir_reference"][ties]) - physical_change
        coef = robust_physical_mix(atmos_change, remaining)
        at_target = b["fields"][idx_b][present, 2] - a["fields"][idx_a][present, 2]
        recommended[present] += coef * at_target
        offset_control[present] += np.median(remaining)
        active[present] = True
        fits.append({"quadrant":q,"common_donor_count":32,"area_atmosphere_shared_mix":coef,
                     "ordinary_donor_change_offset":float(np.median(remaining)),
                     "same_location_donors_outside_600m":True})
    return recommended, offset_control, fits, active


def predict(a, b, common):
    aa, bb, key, counts = common
    idx_a, idx_b = tuple(a["indices"][aa].T), tuple(b["indices"][bb].T)
    band_a, band_b = a["bands"][aa], b["bands"][bb]
    na, nb = band_a[..., 1], band_b[..., 1]
    va, vb = ndvi(band_a[..., 0],na), ndvi(band_b[..., 0],nb)
    change = vb*nb-va*na
    mean_n, mean_v = .5*(na[:, 2]+nb[:, 2]), .5*(va[:, 2]+vb[:, 2])
    vi_contribution = mean_n * (vb[:, 2] - va[:, 2])
    raw_delta = (b["fields"][idx_b]-a["fields"][idx_a])[:, 1]
    atmosphere_shared, offset, use, active = change_calibration(a, b, idx_a, idx_b, raw_delta)
    predictions = {
        "L30_observed_change":change[:,0],
        "official":change[:,1],
        "frozen_area":change[:,2],
        "native_pan_area":change[:,3],
        "area_equal_average":change[:,4],
        "area_ndvi_and_official_nir":vb[:,2]*nb[:,1]-va[:,2]*na[:,1],
        "official_nir_change_area_mean_nir":vi_contribution + mean_v*(nb[:,1]-na[:,1]),
        "uncalibrated_area_nir_change_area_mean_nir":vi_contribution + mean_v*raw_delta,
        "area_nir_with_common_atmosphere_mixture":vi_contribution + mean_v*atmosphere_shared,
        "ordinary_area_nir_change_donor_offset":vi_contribution + mean_v*offset,
    }
    final = counts >= application.PIXELS_PER_90M_CELL
    selected = np.bincount(key, weights=active.astype(float)) >= counts*.99

    def compute(mask):
        if not mask.any():
            return {"cells":0,"scores":{}}
        average = {k:np.bincount(key,weights=v)[mask]/counts[mask] for k,v in predictions.items()}
        reference = average.pop("L30_observed_change")
        return {"cells":int(mask.sum()),"scores":{k:application.values_change(v,reference) for k,v in average.items()}}

    return {"all":compute(final), "identical_shared_donor_support":compute(final & selected), "donor_fits":use}


def summary(rows, subset):
    accepted = [r for r in rows if r["estimates"][subset]["cells"]]
    if not accepted:
        return {"intervals": 0}
    mult = {k:{m:fmean(r["estimates"][subset]["scores"][k][m] for r in accepted) for m in METRICS}
            | {"n_mae_wins_vs_official":sum(r["estimates"][subset]["scores"][k]["mae"] <
                                            r["estimates"][subset]["scores"]["official"]["mae"] for r in accepted)}
            for k in accepted[0]["estimates"][subset]["scores"]}
    return {"intervals":len(accepted), "cells":sum(r["estimates"][subset]["cells"] for r in accepted), "values":mult}


def run():
    baseline = json.loads(evidence.OUT.read_bytes())
    agenda = {(r["area"], *r["dates"]):r for r in baseline["chronological_intervals"]}
    dataset, rows = defaultdict(dict), []
    for label, _, inputs, directions, dates in evidence.panels():
        for r in dates:
            area, day = r["area"],r["day"]
            if not any(a == area and day in (d1,d2) for a,d1,d2 in agenda):
                continue
            k = r["site"],day
            dataset[area][day] = detached(inputs[k],r,directions["measured"][":".join(k)])
        print(label, sum(len(v) for v in dataset.values()), flush=True)
    for (region, d1, d2), r in agenda.items():
        a, b = dataset[region][d1], dataset[region][d2]
        common = matched_cells(a,b)
        result = predict(a,b,common)
        if result["all"]["cells"] != r["matched_90m_cells"]:
            raise ValueError("An application variant changed scored support")
        for method in ("official","frozen_area"):
            np.testing.assert_allclose(result["all"]["scores"][method]["mae"],r["estimates"][method]["mae"],atol=1e-13,rtol=0)
        rows.append({k:r[k] for k in ("area","dates","gap_days")} | {"estimates":result})
    disjoint_keys = {tuple(v) for v in baseline["disjoint_keys"]}
    disjoint = [r for r in rows if (r["area"], *r["dates"]) in disjoint_keys]
    prior = {tuple(v) for v in json.loads(application.OUT.read_bytes())["disjoint_source_keys"]}
    focused = [r for r in rows if (r["area"], *r["dates"]) in prior]
    result = {"scope":"retrospective sensor change evaluation; no receiver labels used in any candidate",
              "paired":rows, "all":summary(rows,"all"),"disjoint":summary(disjoint,"all"),
              "disjoint_exact_same_donors":summary(disjoint,"identical_shared_donor_support"),
              "original_six":summary(focused,"all"),
              "by_region":{a:summary([r for r in disjoint if r["area"]==a],"all") for a in dataset}}
    write_json(OUT,result)
    for k in ("disjoint","disjoint_exact_same_donors","original_six"):
        print(k,result[k]["intervals"],result[k].get("values"),flush=True)


if __name__ == "__main__":
    run()
