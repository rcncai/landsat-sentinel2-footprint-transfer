"""Test measured detector response corrections using actual acquisition footprints."""

import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from hls_v5_bandpass import RAW,SHIFTS,ndvi
from hls_v5_observable_test import closest_published
from hls_v6_atmosphere import prepared_alternative,scene_inputs
from hls_v6_detector_response import integration,sensor_curves
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_overlap_transfer import FEATURES,average,metrics,regr,thin
from hls_v6_spectral_shape import SOURCE_SPECTRA_SHA256
from scientific_replay import verify_source


SPECTRAL_SHAPE = ("B5","B6","B7","B8")
PRODUCT_SHAPE = ("B05","B06","B07","B08")
PRIMARY = ("B04","B8A")


def fit_reference(curves):
    p = RAW/"Pred_BM.csv"
    verify_source(p,SOURCE_SPECTRA_SHA256)
    table = pd.read_csv(p)
    bands = np.arange(500,951,10,dtype=float)
    samples = table[[f"X{int(w)}nm" for w in bands]].to_numpy()
    keep = np.isfinite(samples).all(axis=1)&((samples>=0)&(samples<=1)).all(axis=1)
    samples = samples[keep]
    estimates = {}
    for label in SHIFTS:
        sensor = "S2"+label[-1]
        values = {b:integration(bands,samples,curves[sensor][b]) for b in (*SPECTRAL_SHAPE,"B4","B8A")}
        positive = values["B8A"][:,-1]>.02
        values = {b:v[positive] for b,v in values.items()}
        div = values["B8A"][:,-1]
        design = np.column_stack([values[b][:,-1] for b in SPECTRAL_SHAPE])/div[:,None]
        scale = np.maximum(design.std(axis=0),.015)
        tree = cKDTree(design/scale)
        corrections,coefs = [],[]
        for band in ("B4","B8A"):
            rules = [np.polyfit(values[band][:,j],values[band][:,-1],1).tolist() for j in range(12)]
            target = (values[band][:,[-1]]-values[band][:,:12])/div[:,None]
            corrections.append(target)
            coefs.append(np.array(rules).T)
        estimates[label]=(tree,scale,corrections,coefs)
    return estimates


def calibrate(source,keep,fractions,family,fit):
    official = np.column_stack([source["s",band][keep] for band in PRIMARY])
    n = (official[:,1]-SHIFTS[family][1][1])/SHIFTS[family][1][0]
    shapes = np.column_stack([source["s",band][keep] for band in PRODUCT_SHAPE])/n[:,None]
    tree,scale,target,coefs = fit[family]
    radius,location = tree.query(shapes/scale,k=20)
    weights = 1/(radius*radius+.06)
    weights /= weights.sum(axis=1,keepdims=True)
    ordinary,physical,identity = [],[],[]
    for idx,(band,(a,b)) in enumerate(zip(PRIMARY,SHIFTS[family],strict=True)):
        det = fractions[band][:,keep].T
        value = official[:,idx]
        raw = (value-b)/a
        slopes,intercepts = coefs[idx]
        correction = np.einsum("nj,nji->ni",weights,target[idx][location])
        affine = raw[:,None]*slopes+intercepts
        delta = np.sum(correction*det,axis=1)*n
        ordinary.append(np.sum(affine*det,axis=1)*a+b)
        physical.append(value+a*delta)
        identity.append(det)
    return official,np.column_stack(ordinary),np.column_stack(physical),np.column_stack(identity)


def read_case(scene,m,native,library,prior):
    key = scene["area"],scene["day"]
    p = ROOT/scene["derived_fraction_path"]
    verify_source(p,scene["sha256"])
    with np.load(p,allow_pickle=False) as d:
        fractions = {b:d[b] for b in PRIMARY}
    hn,_,alt,keep,_,_,family = prepared_alternative(m,native)
    descriptors = np.stack([hn["s",band] for band in FEATURES],axis=-1)
    keep &= np.isfinite(descriptors).all(axis=-1)
    keep &= np.logical_and.reduce([a.sum(axis=0)>.999 for a in fractions.values()])
    raw,affine,physical,identity = calibrate(hn,keep,fractions,family,library)
    reference = np.column_stack((hn["l","B04"][keep],hn["l","B05"][keep]))
    r,n = raw.T
    (ar,br),(an,bn) = SHIFTS[family]
    rr,nn = (r-br)/ar,(n-bn)/an
    query = pd.DataFrame({"msi_red":rr,"msi_nir":nn,"hls_nir":n,"msi_ndvi":ndvi(rr,nn)})
    _,baseline,*_ = closest_published(prior[prior.sensor.eq(family)],query)
    rbase = n*(1-baseline)/(1+baseline)
    corrected = physical-raw
    models = {"official":raw,"published_refitted_red":np.column_stack((rbase,n)),
              "per_detector_ordinary_affine":affine,
              "per_detector_physical_shape_red":np.column_stack((physical[:,0],n)),
              "per_detector_physical_shape_both":physical,
              "published_then_per_detector_physical_shape":np.column_stack((rbase,n))+corrected}
    direct = {name:metrics(value,reference) for name,value in models.items()}
    l = np.column_stack([alt[b][keep] for b in PRIMARY])
    design = np.column_stack((descriptors[keep],l,identity))
    pixel_ids = np.full(keep.shape,-1,dtype=int)
    pixel_ids[keep] = np.arange(keep.sum())
    y,x = np.mgrid[:keep.shape[0],:keep.shape[1]]
    category = (y>=keep.shape[0]//2).astype(int)*2+(x>=keep.shape[1]//2).astype(int)
    mixed = np.min(np.stack([f.max(axis=0) for f in fractions.values()]),axis=0)<.999
    edge = ndimage.maximum_filter(mixed,size=5)[keep]
    folds = []
    for q in range(4):
        area = category==q
        receive = pixel_ids[area&keep]
        valid = (ndimage.distance_transform_edt(~area,sampling=30)>=600)&keep
        if len(receive)<100 or not valid.any():
            continue
        rc = thin(valid,8)
        ids = pixel_ids[rc]
        if len(ids)<30:
            continue
        truth = reference[receive]
        def fitted(data,base):
            return np.column_stack([regr(data[ids],reference[ids,i]-base[ids,i],rc,data[receive])[0]
                                    for i in (0,1)])
        augmented = np.column_stack((design,corrected))
        ordinary = raw[receive]+fitted(design,raw)
        ordinary_with_derived = raw[receive]+fitted(augmented,raw)
        conditioned = physical[receive]+fitted(augmented,physical)
        choices = {"official":raw[receive],"published_refitted_red":models["published_refitted_red"][receive],
                   "same_inputs_ordinary_ridge":ordinary,
                   "same_inputs_ordinary_ridge_plus_computed_correction":ordinary_with_derived,
                   "same_inputs_with_detector_physics":conditioned}
        n_edge = int(edge[receive].sum())
        result = {"quadrant":q,"n":len(receive),"donors":len(ids),
                  "scores":{name:metrics(value,truth) for name,value in choices.items()},
                  "seam_proximity_n":n_edge}
        if n_edge>=50:
            result["seam_neighborhood_scores"] = {name:metrics(value[edge[receive]],truth[edge[receive]])
                                                   for name,value in choices.items()}
        folds.append(result)
    return {"region":key[0],"day":key[1],"n_common":int(keep.sum()),"independent_detector_positions":scene["measurements"],
            "median_abs_red_reflectance_adjustment":float(np.median(abs(corrected[:,0]))),
            "direct":direct,"folds":folds,"average_overlap":average([row["scores"] for row in folds])}


def main():
    library = fit_reference(sensor_curves())
    latest = json.loads((RESULTS/"detector_native_footprint_development.json").read_bytes())["scenes"]
    p = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    alternate = {(row["area"],row["day"]):row for row in p if row["status"]=="ok"}
    start = {(pair["area"],pair["day"]):pair for pair in scene_inputs()}
    old = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    rows = []
    for scene in latest:
        key = scene["area"],scene["day"]
        found = read_case(scene,alternate[key],start[key],library,old)
        rows.append(found)
        print(key,{name:round(row["ndvi_mae"],6) for name,row in found["direct"].items()},
              {name:round(row["ndvi_mae"],6) for name,row in found["average_overlap"].items()},flush=True)
    output = {"protocol":"DETECTOR_REAL_PRODUCT_PROTOCOL.md","dates":rows,
              "six_date_direct":average([r["direct"] for r in rows]),
              "six_date_spatial_overlap":average([r["average_overlap"] for r in rows if r["folds"]])}
    write_json(RESULTS/"actual_detector_response_correction.json",output)
    print(json.dumps({k:v for k,v in output.items() if k.startswith("six_date")},indent=2))


if __name__=="__main__":
    main()
