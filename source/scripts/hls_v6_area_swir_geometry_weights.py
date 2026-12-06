"""Test a physically bounded local blend from independent acquisition geometry."""

from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_average_attribution as attribution
import hls_v6_area_external as registered
import hls_v6_area_temporal_headroom as source
import hls_v6_blend_area_footprint as area
import hls_v6_paired_native_statistics as paired
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pan_registration_probe import hp
from hls_v6_pareto_case import NIRV_STATISTIC, asset, metrics
from hls_v6_pareto_statistics import table


OUT = RESULTS / "PAN_AREA_SWIR_GEOMETRY_WEIGHTS.json"
WINDOW = 7
MINIMUM_LOCAL_SUPPORT = .5
NEUTRAL = attribution.AVERAGE
GEOMETRY_HALF = "constant_half_native_geometry"
ORDINARY = "local_swir_unregularized_mixture"
PHYSICAL = "local_swir_uncertainty_weighted_native_geometry"
SWIR1 = ("B06", "B11")
SWIR2 = ("B07", "B12")


def raster_inputs(case):
    masks = [asset(case["layers"],side,"Fmask") for side in ("l","s")]
    clear = np.logical_and.reduce([(np.nan_to_num(a,nan=255.).astype(np.uint16)&63)==0 for a,_ in masks])
    frame = masks[0][1]
    if masks[1][1]!=frame:
        raise ValueError("The two geometry masks must have exactly matching grids")
    observed = {}
    for pair in (SWIR1,SWIR2):
        entries = [asset(case["layers"],side,band) for side,band in zip(("l","s"),pair,strict=True)]
        if any(grid!=frame for _,grid in entries):
            raise ValueError("Independent SWIR frames are no longer aligned to the HLS grid")
        observed[pair] = tuple(hp(np.where(clear & (im>0), im*.0001,np.nan)) for im,_ in entries)
    return observed


def moved(values, metres, frame):
    offsets = np.asarray(metres)/abs(frame[1].a)
    return ndimage.shift(values,offsets,order=1,mode="constant",cval=np.nan,prefilter=False)


def standardize(ref, model, shifted, mask):
    take = mask & np.isfinite(ref+model+shifted)
    if take.sum()<256:
        return None
    middle = [np.median(a[take]) for a in (ref,model)]
    width = [np.median(abs(a[take]-center)) for a,center in zip((ref,model),middle,strict=True)]
    if min(width)<1e-5:
        return None
    observed = (ref-middle[0])/width[0]
    base = (model-middle[1])/width[1]
    warped = (shifted-middle[1])/width[1]
    return observed, base, warped, take


def field_weights(measured, vector, frame, train):
    ref, base = measured
    calibrated = standardize(ref,base,moved(base,vector,frame),train)
    neutral = np.full(base.shape,.5)
    if calibrated is None or np.dot(vector,vector)<1e-12:
        return neutral,neutral,np.zeros(base.shape,dtype=bool),None
    observed, source, aligned, support = calibrated
    change = aligned-source
    deviation = observed-source
    valid = np.isfinite(change+deviation)
    count = ndimage.uniform_filter(valid.astype(float),size=WINDOW,mode="constant")

    def average(values):
        sums = ndimage.uniform_filter(np.where(valid,values,0.),size=WINDOW,mode="constant")
        return np.divide(sums,count,out=np.zeros_like(sums),where=count>0.)

    power = average(change*change)
    cross = average(change*deviation)
    common_residual = deviation[support]-.5*change[support]
    variance = max(float(np.median(common_residual**2)/.4549364),1e-8)
    effective_samples = np.maximum(1.,count*WINDOW**2/9.)
    noise = 12.*variance/effective_samples
    identified = (count>=MINIMUM_LOCAL_SUPPORT) & (power>1e-10)
    raw = np.divide(cross,power,out=neutral.copy(),where=identified)
    shrink = .5 + (cross-.5*power)/(power+noise)
    return np.clip(raw,0.,1.),np.clip(np.where(identified,shrink,.5),0.,1.),identified,variance


def mixture(a,b,value):
    return a+(b-a)*value[:,None]


def independent_evidence(measured, vector, frame, train, receiver, plain, weighted):
    ref, base = measured
    influence = standardize(ref,base,moved(base,vector,frame),train)
    if influence is None:
        return None
    observed, start, end, _ = influence
    keep = receiver & np.isfinite(observed+start+end)
    if keep.sum()<128:
        return None
    change = end[keep]-start[keep]
    remainder = observed[keep]-start[keep]
    return {"n":int(keep.sum()),"mae_scaled_highpass": {name:float(np.mean(abs(remainder-coefficient*change)))
            for name,coefficient in ((GEOMETRY_HALF,.5),(ORDINARY,plain[keep]),(PHYSICAL,weighted[keep]))}}


def observed_products(case,row,directions):
    shortwave = raster_inputs(case)
    yy,xx = np.indices(shortwave[SWIR1][0].shape)
    quadrant = 2*(yy>=yy.shape[0]//2)+(xx>=xx.shape[1]//2)
    for original, receiver, products, truth, frame in attribution.replay_products(case,row,directions):
        q = original["quadrant"]
        # Other shortwave pixels determine global scattering scale and texture noise.
        train = ndimage.distance_transform_edt(quadrant!=q,sampling=30.)>=150.
        vector = directions[q//2]["measurement_shift_row_col_metres"]
        plain,weighted,valid,noise = field_weights(shortwave[SWIR1],vector,frame,train)
        a,only_geometry,b = [products[k] for k in (0,1,7)]
        variants = {
            area.AREA_NO_WARP:a, area.AREA_MEASURED:b, NEUTRAL:.5*(a+b), GEOMETRY_HALF:.5*(a+only_geometry),
            ORDINARY:mixture(a,only_geometry,plain[receiver]), PHYSICAL:mixture(a,only_geometry,weighted[receiver]),
        }
        gain = abs(a[:,1]-truth[:,1])-abs(only_geometry[:,1]-truth[:,1])
        weights = weighted[receiver]
        relation = float(np.corrcoef(gain,weights)[0,1]) if min(np.std(gain),np.std(weights))>1e-10 else None
        evidence = {"swir1_view_model_supported_fraction":float(valid[receiver].mean()),
                      "unregularized_weight_average":float(plain[receiver].mean()),
                      "shrunk_weight_average":float(weights.mean()),
                      "shrunk_weight_absolute_distance_from_half":float(abs(weights-.5).mean()),
                      "held_narrowband_gain_swir1_weight_correlation":relation,
                      "training_noise":noise,
                      "independent_swir2":independent_evidence(shortwave[SWIR2],vector,frame,train,receiver,plain,weighted)}
        yield original, receiver, truth, frame, variants, evidence


def evaluate(case,row,directions):
    folds = []
    for original, receiver, truth, _, variants, evidence in observed_products(case,row,directions):
        measured = {name:metrics(p,truth) for name,p in variants.items()}
        saved = original["limited_donor_scores"]["32"]
        for name in (area.AREA_NO_WARP,area.AREA_MEASURED):
            registered.recompare(saved[name],measured[name])
        folds.append({"quadrant":original["quadrant"],"n":int(receiver.sum()),
                      "limited_donor_scores":{"32":measured}} | evidence)
    return {k:row[k] for k in ("area","site","day")} | {"overlap_folds":folds}


def summary(records):
    data = table(records)
    with patch.multiple(paired,CANDIDATE=PHYSICAL,METRICS=paired.METRICS+(NIRV_STATISTIC,)):
        combined = paired.robust_summary(data)
    geometry = []
    for r in records:
        held = [q["independent_swir2"] for q in r["overlap_folds"] if q["independent_swir2"] is not None]
        if held:
            geometry.append({"area":r["area"],"day":r["day"], "n":sum(q["n"] for q in held),
                             "scores":{name:{"loss":fmean(q["mae_scaled_highpass"][name] for q in held)}
                                       for name in (GEOMETRY_HALF,ORDINARY,PHYSICAL)}})
    with patch.multiple(paired,CANDIDATE=PHYSICAL,METRICS=("loss",)):
        independent = paired.robust_summary(geometry)
    independent["n_scored_pixels_dates"] = sum(r["n"] for r in geometry)
    return {"product":combined,"independent_swir2":independent}


def run():
    records, previously_validated, inputs = [], [], {}
    for panel,digest,cases,geom,rows in source.panels():
        for row in rows:
            if not row["overlap_folds"]:
                continue
            key = row["site"], row["day"]
            result = evaluate(cases[key],row,geom["measured"][":".join(key)])
            records.append(result)
            if panel!="iowa_lublin":
                previously_validated.append(result)
        inputs[panel] = digest
        print(panel,len(records),flush=True)
    full, pooled = summary(records), summary(previously_validated)
    write_json(OUT,{"scope":"retrospective product probe using independent sensor bands, without tuning on NIR receivers",
                    "source_freeze_sha256":inputs,"window_pixels_per_side":WINDOW,
                    "swir1_used_to_estimate_weights": SWIR1, "swir2_used_to_verify_geometry":SWIR2,
                    "narrowband_used_to_evaluate_the_result":True,
                    "prior_weight":.5,"prior_variance_1_over_12":True,
                    "effective_sample_area_pixels":9,"same_original_32_optical_donors":True,
                    "original_panels":full,"reopened_two_area_validation_panels":pooled,"records":records})
    for item in (full,pooled):
        p=item["product"]
        print(p["n_dates"],{name:p["contrasts_to_primary_method"][name]["nir_mae"] for name in
                            (NEUTRAL,GEOMETRY_HALF,ORDINARY)},flush=True)
        print("SWIR2 loss",item["independent_swir2"].get("mean_date_scores"),flush=True)


if __name__ == "__main__":
    run()
