"""Quantify how much local BRDF coefficients could explain in the actual NIR residual."""

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from unittest.mock import patch

import hls_v6_area_external as study
import hls_v6_area_pan_sparse as pan
import hls_v6_area_temporal_headroom as sources
import hls_v6_blend_area_footprint as area
import hls_v6_blend_product as fit
import hls_v6_paired_native_statistics as statistics
from hls_v6_area_radiometric_headroom import optical_fold
from hls_v6_atmosphere import BRDF, kernels, prepared_alternative
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table


OUT = RESULTS / "PAN_AREA_OBSERVED_BRDF_HEADROOM.json"
HLS_REFERENCE = "https://hls.gsfc.nasa.gov/algorithms/"
CANDIDATE = "sparse_pair_local_brdf_relative_kernel"
OFFSET = "sparse_pair_constant_nir_residual"
RATIO = "sparse_pair_constant_relative_nir_residual"
B8A = np.asarray(BRDF["B8A"])
GEO_VOL = B8A[1:] / B8A[0]
ENVELOPE = 2.


def from_angles(a, side):
    return np.stack(kernels(a[side,"SZA"], a[side,"VZA"], a[side,"SAA"]-a[side,"VAA"]),axis=-1)


def build_ratio(s, l, geo_vol):
    correction = (1.+l@geo_vol)/(1.+s@geo_vol)
    return correction/((1.+l@GEO_VOL)/(1.+s@GEO_VOL))


def candidates(s, l):
    limits = np.array([np.full(2,0.),[0.,ENVELOPE*GEO_VOL[1]],
                       [ENVELOPE*GEO_VOL[0],0.], ENVELOPE*GEO_VOL])
    possible = np.column_stack([build_ratio(s,l,coef) for coef in limits])
    return possible.min(axis=1),possible.max(axis=1)


def envelope(s, l, prior, reference):
    lower, upper = candidates(s,l)
    before = abs(prior-reference)
    best = np.clip(reference,prior*lower,prior*upper)
    after = abs(best-reference)
    return {"median_possible_positive_adjustment":float(np.median(prior*(upper-1.))),
            "median_possible_negative_adjustment":float(np.median(prior*(lower-1.))),
            "median_absolute_physical_correction_span":float(np.median(prior*(upper-lower))),
            "reference_only_upper_bound_mean_gain":float(np.mean(before-after)),
            "remaining_mae_after_reference_only_upper_bound":float(after.mean()),
            "receiver_error_inside_envelope_fraction":float(np.mean(after<=1e-12))}


def estimate(s,l,predict,reference,reliability):
    def residual(u):
        return (reference-predict*build_ratio(s,l,GEO_VOL*u))*np.sqrt(reliability)
    return least_squares(residual,[1.,1.],bounds=(0.,ENVELOPE),loss="soft_l1",f_scale=.01).x


def frame(base, narrow):
    return np.column_stack((base[:,0],np.clip(narrow,.00005,1.)))


def analyze(case, row, shifts):
    official, truth, grid, prior, _, real, geometry, alternate, native, *_ = area.prepare_transfer(case,shifts)
    optical, *_ = prepared_alternative(case["alternate"],case)
    s,l = [from_angles(optical,v) for v in ("s","l")]
    supported = np.isfinite(s+l).all(axis=-1)
    s,l = [np.where(supported[...,None],kernel,0.) for kernel in (s,l)]
    y,x=np.indices(grid[0])
    q=2*(y>=grid[0][0]//2)+(x>=grid[0][1]//2)
    folds = []
    for fold in row["overlap_folds"]:
        quadrant=fold["quadrant"]
        here = q==quadrant
        local = real&here
        sources = fit.thin(real & (ndimage.distance_transform_edt(~here,sampling=30.)>=600.),8)
        selected = fit.space_filling_indices(sources,32)
        ties = tuple(v[selected] for v in sources)
        w = 1./(1.+(((prior[ties]-official[ties])/[.003,.010])**2).mean(axis=1))
        _,_,coarse,atm=geometry[quadrant//2]
        fields=((native, alternate), (coarse,atm))
        _, baseline = optical_fold(*fields,truth,ties,local,w)
        correction, _ = pan.crossfitted_anchors(fields,truth,ties,w)
        label = truth[ties][:,1]
        predicted = label-correction
        estimate_ratio=estimate(s[ties],l[ties],predicted,label,w)
        target = baseline[:,1]
        expected = fold["limited_donor_scores"]["32"]
        actual = truth[local]
        base = metrics(baseline,actual)
        study.recompare(expected[area.AREA_NO_WARP],base)
        if not np.isfinite(np.r_[s[local].ravel(),l[local].ravel(),estimate_ratio]).all():
            raise ValueError("The original angular support needs finite BRDF features")
        models = {area.AREA_NO_WARP:base, area.AREA_MEASURED:expected[area.AREA_MEASURED],
                  CANDIDATE:metrics(frame(baseline,target*build_ratio(s[local],l[local],GEO_VOL*estimate_ratio)),actual),
                  OFFSET:metrics(frame(baseline,target+np.median(correction)),actual),
                  RATIO:metrics(frame(baseline,target*np.median(label/predicted)),actual)}
        folds.append({"quadrant":quadrant,"n":fold["n"],"limited_donor_scores":{"32":models},
                      "fitted_geo_and_vol_multipliers":estimate_ratio.tolist(),
                      "sensor_angle_available_fraction":float(np.mean(supported[local])),
                      "reference_informed_spatial_upper_bound":envelope(s[local],l[local],target,actual[:,1])})
    return {k:row[k] for k in ("area","site","day")} | {"overlap_folds":folds}


def run():
    rows, documents = [], {}
    for panel, sha, cases, angles, archived in sources.panels():
        for r in archived:
            if not r["overlap_folds"]:
                continue
            k = r["site"],r["day"]
            rows.append(analyze(cases[k],r,angles["measured"][":".join(k)]))
        documents[panel]=sha
        print(panel,len(rows),flush=True)
    with patch.multiple(statistics,CANDIDATE=CANDIDATE,METRICS=statistics.METRICS+(NIRV_STATISTIC,)):
        results = statistics.robust_summary(table(rows))
    key="reference_informed_spatial_upper_bound"
    diagnostic = {k:float(np.mean([np.mean([f[key][k] for f in d["overlap_folds"]]) for d in rows]))
                  for k in rows[0]["overlap_folds"][0][key]}
    report = {"theory":"Ross-Li local vs fixed correction ratio applied against original same-day L30",
              "hls_source":HLS_REFERENCE,"geometric_and_volumetric_ratio_to_hls_in_diagnostic":[0.,ENVELOPE],
              "source_panel_hashes":documents,"diagnostic_only_actual_receiver_upper_bound":diagnostic,
              "contrast_models":results,"rows":rows}
    write_json(OUT, report)
    print(diagnostic,flush=True)
    for n,v in results["contrasts_to_primary_method"].items():
        x=v["nir_mae"]
        print(n,x["gain_over_control"],x["n_dates_won"],flush=True)


if __name__=="__main__":
    run()
