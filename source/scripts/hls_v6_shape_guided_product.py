"""Test whether independent vegetation shape can select between actual atmospheric retrievals."""

import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from hls_v5_bandpass import SHIFTS, ndvi, responses
from hls_v5_observable_test import closest_published
from hls_v5_products import GREEN_SHIFT
from hls_v6_atmosphere import prepared_alternative, scene_inputs
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_spectral_shape import ground, linear_fit, relative_curves


STRUCTURE = ("B05", "B06", "B07", "B08")
REAL_FEATURES = ("official_g", "official_r", "official_n", "edge5", "edge6", "edge7", "wide",
                 "swir1", "swir2", "other_blue", "other_green", "other_red", "other_nir", "aot", "qa_s")
ALPHAS = (0., 1e-4, 3e-3, .03, .3)


def shape_prior(training, structures):
    anchors = training[list(STRUCTURE)].to_numpy()/training.B8A.to_numpy()[:, None]
    scale = np.maximum(anchors.std(axis=0), .025)
    query = cKDTree(anchors/scale)
    distances, indices = query.query(structures/scale, k=20)
    g, b = GREEN_SHIFT[training.sensor.iloc[0]]
    target = np.column_stack((g*training.B03+b, training.oli_red))/training.hls_nir.to_numpy()[:,None]
    weights = 1/(distances**2+.06)
    weights /= weights.sum(axis=1, keepdims=True)
    nearby = target[indices]
    mean = np.einsum("nk,nkd->nd", weights, nearby)
    uncertainty = np.einsum("nk,nkd->nd", weights, (nearby-mean[:,None,:])**2)+.015**2
    return mean, uncertainty, distances[:,0]


def extract(pairs, fields):
    prior = pd.read_csv(ROOT / "results/hls_bandpass_v5/grassland_paired_spectra.csv")
    development = {(p["area"],p["day"]):p for p in scene_inputs()}
    for actual in pairs:
        if actual["status"]!="ok":
            continue
        key = actual["area"], actual["day"]
        scene = development[key]
        a, external, alt, keep, s_qa, _, camera = prepared_alternative(actual, scene)
        keep &= ((a["s","B8A"] > .05) & (alt["B8A"] > .05) &
                 np.logical_and.reduce([np.isfinite(a["s",k]) for k in (*STRUCTURE,"B11","B12")]))
        if keep.sum() < 100:
            continue
        x = {key: value[keep].astype(float) for key, value in {
            "official_g": a["s","B03"], "official_r": a["s","B04"], "official_n": a["s","B8A"],
            "edge5": a["s","B05"], "edge6": a["s","B06"], "edge7": a["s","B07"], "wide": a["s","B08"],
            "swir1": a["s","B11"], "swir2": a["s","B12"], "other_blue": alt["B02"],
            "other_green": alt["B03"], "other_red": alt["B04"], "other_nir": alt["B8A"],
            "aot": external["AOT"], "qa_s": s_qa, "truth_red": a["l","B04"], "truth_nir": a["l","B05"],
        }.items()}
        n = x["official_n"]
        l = np.column_stack((x["official_g"], x["official_r"]))/n[:,None]
        r = np.column_stack((x["other_green"], x["other_red"]))/x["other_nir"][:,None]
        dr = r-l
        (ra, rb), (na, nb) = SHIFTS[camera]
        raw_red, raw_nir = (x["official_r"]-rb)/ra, (n-nb)/na
        shape = np.column_stack([x[k] for k in ("edge5","edge6","edge7","wide")])/raw_nir[:,None]
        desired, variance, gap = shape_prior(fields[fields.sensor.eq(camera)], shape)
        precision = 1/variance
        weight = np.clip((np.sum((desired-l)*dr*precision,axis=1)+.5)/(np.sum(dr**2*precision,axis=1)+1),0,1)
        weight = np.where(gap<1.25, weight, .5)
        array = np.zeros_like(keep, dtype=float)
        array[keep] = weight
        coverage = ndimage.gaussian_filter(keep.astype(float), 1.5)
        smooth = ndimage.gaussian_filter(array, 1.5)[keep]/coverage[keep]
        pub = pd.DataFrame({"msi_red":raw_red,"msi_nir":raw_nir,"hls_nir":n,"msi_ndvi":ndvi(raw_red, raw_nir)})
        _, refitted_red_vi, *_ = closest_published(prior[prior.sensor.eq(camera)], pub)
        yield {"key": key, "data": x, "rc": np.argwhere(keep), "training": np.column_stack([x[k] for k in REAL_FEATURES]),
               "normalized_alternate_r": r[:,1]*n, "shape_method_r": (l[:,1]+smooth*dr[:,1])*n,
               "shape_mean_weight": float(smooth.mean()), "published_red": n*(1-refitted_red_vi)/(1+refitted_red_vi),
               "oracle_segment_r": np.clip(n*x["truth_red"]/x["truth_nir"], np.minimum(l[:,1],r[:,1])*n, np.maximum(l[:,1],r[:,1])*n)}


def select_samples(items):
    design, truth = [], []
    for item in items:
        idx = np.linspace(0,len(item["training"])-1,min(1200,len(item["training"])),dtype=int)
        design.append(item["training"][idx])
        truth.append(item["data"]["truth_red"][idx])
    return np.vstack(design), np.concatenate(truth)


def fit_other_regions(cases, area):
    other = [r for r in cases if r["key"][0] != area]
    available = sorted({row["key"][0] for row in other})
    costs = {}
    for alpha in ALPHAS:
        local = []
        for dev in available:
            train, y = select_samples([x for x in other if x["key"][0]!=dev])
            verify = [x for x in other if x["key"][0]==dev]
            predictor = linear_fit(train,y,alpha)
            local.append(np.mean([np.mean(abs(predictor(x["training"])-x["data"]["truth_red"])) for x in verify]))
        costs[alpha] = np.mean(local)
    picked = min(costs,key=costs.get)
    train, y = select_samples(other)
    return linear_fit(train,y,picked),picked


def oracle_scale(obs, x, reference):
    red0, red1 = x["official_r"], obs["normalized_alternate_r"]
    nir = x["official_n"]
    weights = np.linspace(0, 1, 21)
    err = np.abs(ndvi(red0[None,:]+weights[:,None]*(red1-red0)[None,:],nir[None,:])-reference)
    best = np.argmin(err.mean(axis=1))
    r, c = obs["rc"].T//32
    block = 32*r+c
    pieces, size = [], []
    qa = x["qa_s"]
    for index in np.unique(block):
        inside = block == index
        pieces.append(float(err[:,inside].mean(axis=1).min()))
        size.append(int(inside.sum()))
    context, n = [], []
    for value in np.unique(qa):
        keep = qa == value
        context.append(float(err[:,keep].mean(axis=1).min()))
        n.append(int(keep.sum()))
    return {"date_best_shared_weight":float(weights[best]),"date_best_shared_ndvi_mae":float(err[best].mean()),
            "block_32_best_ndvi_mae":float(np.average(pieces,weights=size)),
            "source_qa_class_best_ndvi_mae":float(np.average(context,weights=n))}


def main():
    file = RESULTS/"same_msi_alternate_atmosphere_receipts.json"
    pairs = json.loads(file.read_bytes())["pairs"]
    curves, sensor = relative_curves(), responses()
    learned_fields = ground(curves,sensor["Landsat-8"])
    cases = list(extract(pairs, learned_fields))
    alternates = {name:fit_other_regions(cases,name) for name in sorted({c["key"][0] for c in cases})}
    date_metrics, flat = [], []
    for obs in cases:
        location, day = obs["key"]
        baseline, ridge = alternates[location]
        x = obs["data"]
        vi = ndvi(x["truth_red"],x["truth_nir"])
        estimates = {"official": x["official_r"], "sen2cor_equal_brightness":obs["normalized_alternate_r"],
                     "ordinary_equal_blend": .5*(x["official_r"]+obs["normalized_alternate_r"]),
                     "published_red": obs["published_red"], "strong_ridge_other_regions":baseline(obs["training"]),
                     "shape_guided_alt": obs["shape_method_r"], "reference_informed_available_bracket":obs["oracle_segment_r"]}
        result = {k:{"ndvi_mae":float(np.mean(abs(ndvi(r,x["official_n"])-vi))),
                     "red_mae":float(np.mean(abs(r-x["truth_red"])))} for k,r in estimates.items()}
        date_metrics.append({"region":location,"date":day,"common_support":len(vi),"ridge_alpha":ridge,
                             "shape_blend_mean":obs["shape_mean_weight"],"scores":result,"oracle_by_group":oracle_scale(obs,x,vi)})
        flat.append({"region":location,"date":day,"n":len(vi),**{k:v["ndvi_mae"] for k,v in result.items()}})
    mean = {key:{m: float(np.mean([row["scores"][key][m] for row in date_metrics])) for m in ("ndvi_mae","red_mae")}
            for key in date_metrics[0]["scores"]}
    scales = {k:float(np.mean([row["oracle_by_group"][k] for row in date_metrics])) for k in date_metrics[0]["oracle_by_group"]}
    write_json(RESULTS/"shape_guided_real_product_development.json",
               {"scope":"development only; ridge tunes on other development regions; bracket is reference-informed diagnostic",
                "primary_aggregation":"equal dates", "equal_date":mean,"oracle_by_group_equal_date":scales,"dates":date_metrics})
    pd.DataFrame(flat).to_csv(RESULTS/"shape_guided_real_product_dates.csv",index=False,float_format="%.10g",lineterminator="\n")
    print(json.dumps(mean,indent=2))
    print("Diagnostic aggregation",scales)


if __name__=="__main__":
    main()
