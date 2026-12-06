"""Check whether a measurable common SWIR/NIR edge supports local geometric transfer."""

from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_average_attribution as attribution
import hls_v6_area_swir_geometry_weights as swir
import hls_v6_area_temporal_headroom as source
import hls_v6_blend_area_footprint as area
import hls_v6_paired_native_statistics as paired
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pan_registration_probe import hp
from hls_v6_pareto_case import NIRV_STATISTIC, asset, metrics
from hls_v6_pareto_statistics import table


OUT = RESULTS / "PAN_AREA_SWIR_NIR_EDGE_TRANSFER.json"
METHOD = "shared_edge_support_for_swir_geometric_weight"
MIN_R_SQUARED = .5
MIN_PIXELS = 128
SCOPES = ("unfiltered","half_or_more_shared_variance","less_than_half_shared_variance")


def shared_variance(narrow, observed_swir, vector, frame):
    x, y = [swir.moved(band,vector,frame)-band for band in (narrow,observed_swir)]
    valid = np.isfinite(x+y)
    window = swir.WINDOW
    counts = ndimage.uniform_filter(valid.astype(float), size=window, mode="constant")

    def local_mean(data):
        t = ndimage.uniform_filter(np.where(valid,data,0.), size=window, mode="constant")
        return np.divide(t,counts,out=np.zeros_like(t),where=counts>0.)

    mx, my = local_mean(x), local_mean(y)
    vx, vy = local_mean(x*x)-mx*mx, local_mean(y*y)-my*my
    cross = local_mean(x*y)-mx*my
    identified = (counts>=swir.MINIMUM_LOCAL_SUPPORT) & (vx>1e-12) & (vy>1e-12)
    r2 = np.divide(cross*cross,vx*vy,out=np.zeros_like(x),where=identified)
    return np.clip(r2,0.,1.),identified


def evaluate(case, row, directions):
    shortwave = swir.raster_inputs(case)
    b8a,_ = asset(case["layers"],"s","B8A")
    narrow = hp(np.where((b8a>0) & np.isfinite(shortwave[swir.SWIR1][1]),b8a*.0001,np.nan))
    y,x = np.indices(narrow.shape)
    quadrant = 2*(y>=y.shape[0]//2)+(x>=x.shape[1]//2)
    stages = {name:[] for name in SCOPES}
    diagnostic = []
    for original, receiver, products, truth, frame in attribution.replay_products(case,row,directions):
        q = original["quadrant"]
        train = ndimage.distance_transform_edt(quadrant!=q,sampling=30.)>=150.
        vector = directions[q//2]["measurement_shift_row_col_metres"]
        simple, prior, swir_valid, _ = swir.field_weights(shortwave[swir.SWIR1],vector,frame,train)
        agreement, valid = shared_variance(narrow,shortwave[swir.SWIR1][1],vector,frame)
        visible = valid[receiver] & swir_valid[receiver]
        r2 = np.where(visible,agreement[receiver],0.)
        weight = .5 + r2*(prior[receiver]-.5)
        a, c, b = (products[i] for i in (0,1,7))
        variants = {area.AREA_NO_WARP:a, swir.NEUTRAL:.5*(a+b),swir.GEOMETRY_HALF:.5*(a+c),
                    swir.ORDINARY:swir.mixture(a,c,simple[receiver]),
                    swir.PHYSICAL:swir.mixture(a,c,prior[receiver]),METHOD:swir.mixture(a,c,weight)}
        groups = (np.full(len(truth),True), visible & (r2>=MIN_R_SQUARED), visible & (r2<MIN_R_SQUARED))
        for name, mask in zip(SCOPES,groups,strict=True):
            if name==SCOPES[0] or mask.sum()>=MIN_PIXELS:
                results = {label:metrics(p[mask],truth[mask]) for label,p in variants.items()}
                stages[name].append({"quadrant":q, "n":int(mask.sum()), "limited_donor_scores":{"32":results}})
        diagnostic.append({"quadrant":q,"original_receiver_pixels":len(truth),
                           "n_with_measurable_variance":int(visible.sum()),"n_with_high_shared_variance":int(groups[1].sum()),
                           "mean_shared_variance_on_measurable_pixels":float(r2[visible].mean()) if visible.any() else None})
    return {k:row[k] for k in ("area","site","day")} | {"by_support":stages,"receiver_support":diagnostic}


def summarize(rows):
    results = {}
    for group in SCOPES:
        dates = [r | {"overlap_folds":r["by_support"][group]} for r in rows if r["by_support"][group]]
        with patch.multiple(paired,CANDIDATE=METHOD,METRICS=paired.METRICS+(NIRV_STATISTIC,)):
            r = paired.robust_summary(table(dates))
        r["n_pixels_dates"] = sum(f["n"] for row in dates for f in row["overlap_folds"])
        results[group] = r
    return results


def run():
    records, previously_validated, sources = [], [], {}
    for panel,digest,cases,geometry,rows in source.panels():
        for r in rows:
            if not r["overlap_folds"]:
                continue
            case = r["site"],r["day"]
            record = evaluate(cases[case],r,geometry["measured"][":".join(case)])
            records.append(record)
            if panel!="iowa_lublin":
                previously_validated.append(record)
        sources[panel] = digest
        print(panel,len(records),flush=True)
    full, external = summarize(records), summarize(previously_validated)
    write_json(OUT,{"scope":"pre-specified 50 percent shared-variance diagnostic before weight scoring on previously opened dates",
                    "same_frozen_optical_donors":32,"same_sensor_differentials":"S30 B8A and B11 over the measured PAN displacement",
                    "receiver_landsat_narrowband_used_only_for_scoring":True,"threshold_r_squared":MIN_R_SQUARED,
                    "minimum_pixels_per_fold_in_each_subset":MIN_PIXELS,"source_freeze_sha256":sources,
                    "full_open_panels":full,"reopened_two_area_validation_panels":external,"observations":records})
    for label, row in external.items():
        print(label,row["n_dates"],row.get("n_by_area"),row["n_pixels_dates"],flush=True)
        if row["n_dates"]:
            for name in (swir.NEUTRAL,swir.GEOMETRY_HALF,swir.PHYSICAL):
                print(name,row["contrasts_to_primary_method"][name]["nir_mae"],flush=True)


if __name__=="__main__":
    run()
