"""Test operational availability of spatially separated same-day OLI donors."""

import json

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from hls_v5_bandpass import SHIFTS,ndvi
from hls_v5_observable_test import closest_published
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_atmosphere import prepared_alternative,scene_inputs
from hls_v6_spectral_shape import linear_fit


FEATURES = ("B01","B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12","SZA","VZA")
ALPHAS = (0.,1e-4,.001,.01,.1,.5,2.)
MAP_DATES = {("julich","2024-06-25"),("julich","2024-10-23")}


def thin(mask, spacing):
    y,x = np.nonzero(mask)
    block = np.ravel_multi_index((y//spacing,x//spacing),
                                  tuple((n+spacing-1)//spacing for n in mask.shape))
    center = (spacing-1)/2
    near = (y%spacing-center)**2+(x%spacing-center)**2
    order = np.lexsort((x,y,near,block))
    first = np.r_[True,np.diff(block[order])!=0]
    p = order[first]
    return y[p],x[p]


def regr(x,y,rc,test):
    coarse = np.array(rc)//32
    group = (coarse[0]+2*coarse[1])%4
    folds = [group==u for u in np.unique(group) if ((group==u).sum()>=5 and (group!=u).sum()>=20)]
    if len(folds)<2:
        alpha = .1
    else:
        def score(alpha):
            return np.mean([np.mean(abs(linear_fit(x[~h],y[~h],alpha)(x[h])-y[h])) for h in folds])
        alpha = min(ALPHAS,key=score)
    return linear_fit(x,y,alpha)(test),alpha


def metrics(estimate,truth):
    r,n = np.clip(estimate,.00005,1).T
    tr,tn = truth.T
    e = ndvi(r,n)-ndvi(tr,tn)
    return {"red_mae":float(np.mean(abs(r-tr))),"nir_mae":float(np.mean(abs(n-tn))),
            "ndvi_mae":float(np.mean(abs(e))),"ndvi_bias":float(np.mean(e))}


def score_case(key,a,alt,keep,camera,prior,map_grid=None):
    layers = np.stack([a["s",band] for band in FEATURES],axis=-1)
    keep &= np.isfinite(layers).all(axis=-1)
    official = layers[:,:, [FEATURES.index("B04"),FEATURES.index("B8A")]]
    reference = np.stack([a["l","B04"],a["l","B05"]],axis=-1)
    alternative = np.stack([alt["B04"],alt["B8A"]],axis=-1)
    y,x = np.mgrid[:keep.shape[0],:keep.shape[1]]
    quadrants = ((y>=keep.shape[0]//2).astype(int)*2)+(x>=keep.shape[1]//2).astype(int)
    row = []
    raster = np.full((4,*keep.shape),-9999,dtype=np.float32) if map_grid else None
    for quadrant in range(4):
        scene = quadrants==quadrant
        target = keep & scene
        donor = keep & (ndimage.distance_transform_edt(~scene,sampling=30)>=600)
        if target.sum()<100 or not donor.any():
            continue
        rc = thin(donor,8)
        if rc[0].size<30:
            continue
        t = reference[target]
        f = official[target]
        r,n = f.T
        (rs,rb),(ns,nb) = SHIFTS[camera]
        u,v = (r-rb)/rs,(n-nb)/ns
        env = pd.DataFrame({"msi_red":u,"msi_nir":v,"hls_nir":n,"msi_ndvi":ndvi(u,v)})
        _,published,*_ = closest_published(prior[prior.sensor.eq(camera)],env)
        pub = np.column_stack((n*(1-published)/(1+published),n))
        d = reference[rc]-official[rc]
        d0,d1 = np.median(d,axis=0)
        gain = np.median(np.log(reference[rc]/official[rc]),axis=0)
        ridge_predictions, alpha = [],[]
        design = np.concatenate([layers,alternative],axis=-1)
        for idx in range(2):
            dfit,lam = regr(design[rc],d[:,idx],rc,design[target])
            ridge_predictions.append(dfit)
            alpha.append(lam)
        alts = {"hls_official":f,"published_red":pub,
                "donor_median_red":f+[d0,0],"donor_median_two_bands":f+[d0,d1],
                "donor_median_two_band_ratios":f*np.exp(gain),
                "donor_same_inputs_spatially_tuned_ridge":f+np.column_stack(ridge_predictions),
                "ordinary_alternate_equal_brightness":np.column_stack((n*alternative[target][:,0]/alternative[target][:,1],n))}
        results = {k:metrics(v,t) for k,v in alts.items()}
        if raster is not None:
            observed = ndvi(*t.T)
            before = ndvi(*f.T)
            after = ndvi(*np.clip(alts["donor_same_inputs_spatially_tuned_ridge"],.00005,1).T)
            raster[:,target] = np.vstack([observed,before,after,abs(after-observed)-abs(before-observed)])
        row.append({"quadrant":quadrant,"n_receiver":int(target.sum()),"n_donor":len(rc[0]),
                    "red_donor_offset":float(d0),"nir_donor_offset":float(d1),
                    "ridge_alpha":alpha,"scores":results})
    if raster is not None:
        directory = RESULTS/"figures"
        directory.mkdir(exist_ok=True)
        name = directory/f"overlap_{key[0]}_{key[1]}_ordinary_ridge.tif"
        transform,crs = map_grid
        with rasterio.open(name,"w",driver="GTiff",height=keep.shape[0],width=keep.shape[1],
                           count=4,dtype="float32",crs=crs,transform=transform,nodata=-9999,
                           compress="deflate") as output:
            output.write(raster)
            output.descriptions = ("Observed same-day L30 NDVI","Official S30 NDVI",
                                   "Separately calibrated ordinary S30 NDVI",
                                   "Ordinary minus official absolute error")
            output.update_tags(reference="Same-day Landsat withheld at all displayed receivers",
                               use="Development cross-fit demonstration across four independent spatial folds",
                               minimum_donor_distance_m=600)
    return {"area":key[0],"day":key[1],"folds":row}


def average(data):
    return {method:{var:float(np.mean([row[method][var] for row in data])) for var in data[0][method]}
            for method in data[0]} if data else {}


def main():
    same = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    originals = {(r["area"],r["day"]):r for r in scene_inputs()}
    ground_prior = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    output = []
    for m in same:
        if m["status"]!="ok":
            continue
        key = m["area"],m["day"]
        a,_,alt,keep,_,_,c = prepared_alternative(m,originals[key])
        grid = None
        if key in MAP_DATES:
            file = next(r["path"] for r in originals[key]["layers"] if r["side"]=="s" and r["band"]=="B04")
            with rasterio.open(ROOT/file) as f:
                grid = f.transform,f.crs
        row = score_case(key,a,alt,keep,c,ground_prior,grid)
        row["average"] = average([r["scores"] for r in row["folds"]])
        output.append(row)
        print(key,len(row["folds"]),{m:round(v["ndvi_mae"],6) for m,v in row["average"].items()},flush=True)
    total = average([r["average"] for r in output if r["average"]])
    write_json(RESULTS/"same_overpass_spatial_transfer.json",
               {"protocol":"OVERLAP_DIAGNOSTIC_PROTOCOL.md","n_dates":sum(bool(r["folds"]) for r in output),
                "equal_date":total,"results":output})
    print(json.dumps(total,indent=2))


if __name__=="__main__":
    main()
