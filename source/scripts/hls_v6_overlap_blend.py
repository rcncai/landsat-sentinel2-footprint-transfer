"""Test whether real processing disagreement plus remote ties supports blending."""

import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.special import expit
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

from hls_v5_bandpass import SHIFTS,ndvi
from hls_v5_observable_test import closest_published
from hls_v6_atmosphere import prepared_alternative,scene_inputs
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_overlap_transfer import FEATURES,average,metrics,regr,thin


def context(values):
    center = np.median(values,axis=0)
    width = np.median(abs(values-center),axis=0)
    return np.clip((values-center)/np.maximum(width,[.001,.015]),-4,4)


def atmospheric_blend(r,n,q,g,y,donors,conditional):
    w = np.column_stack((np.ones(len(r)),g)) if conditional else np.ones((len(r),1))
    physical = np.column_stack((np.ones(len(r)),n-np.median(n[donors])))

    def adjusted(params,keep):
        alpha = expit(w[keep]@params[2:])
        return r[keep]+physical[keep]@params[:2]+alpha*q[keep]

    def residuals(params):
        rh = np.maximum(adjusted(params,donors),1e-5)
        residual = (ndvi(rh,n[donors])-y[donors])/.02
        regularization = np.sqrt(.7)*params[2:]
        return np.r_[residual,regularization]

    bounds = np.array([.022,.18,*([2.5]*w.shape[1])])
    fit = least_squares(residuals,np.zeros(len(bounds)),bounds=(-bounds,bounds),
                        loss="soft_l1",f_scale=.7)
    if not fit.success:
        raise ValueError(f"Atmospheric blend fitting failed: {fit.message}")
    return adjusted(fit.x,slice(None)),fit.x.tolist()


def same_input_rbf(design,response,coordinates,target):
    roots=np.array(coordinates)//32
    group=(roots[0]+2*roots[1])%4
    folds=[group==j for j in np.unique(group) if ((group==j).sum()>=5 and (group!=j).sum()>=20)]
    settings=(.01,.1,.7,3.)

    def refit(train,verify,alpha):
        scaler=StandardScaler().fit(design[train])
        x=scaler.transform(design[train])
        reg=KernelRidge(alpha=alpha,kernel="rbf",gamma=1/design.shape[1])
        base=response[train].mean()
        reg.fit(x,response[train]-base)
        return reg.predict(scaler.transform(verify))+base

    if len(folds)>1:
        def cost(alpha):
            return np.mean([np.mean(abs(refit(~h,design[h],alpha)-response[h])) for h in folds])
        selected=min(settings,key=cost)
    else:
        selected=.1
    full=np.ones(len(design),dtype=bool)
    return refit(full,target,selected),selected


def test_pair(match,scene,prior):
    source,native_alt,other,keep,_,_,camera=prepared_alternative(match,scene)
    layers=np.stack([source["s",band] for band in FEATURES],axis=-1)
    keep &= np.isfinite(layers).all(axis=-1)&(other["B8A"]>.045)&(other["B04"]>.0)
    output=np.column_stack((source["s","B04"][keep],source["s","B8A"][keep]))
    observed=np.column_stack((source["l","B04"][keep],source["l","B05"][keep]))
    alternative=np.column_stack((other["B04"][keep],other["B8A"][keep]))
    r,n=output.T
    ra,na=alternative.T
    difference=(ra/na)*n-r
    spectral_d=(other["B02"]-source["s","B02"]-other["B03"]+source["s","B03"])[keep]
    atmospheric_context=context(np.column_stack((spectral_d,native_alt["AOT"][keep])))
    (u,b),(v,c)=SHIFTS[camera]
    raw_r,raw_n=(r-b)/u,(n-c)/v
    values=pd.DataFrame({"msi_red":raw_r,"msi_nir":raw_n,"hls_nir":n,"msi_ndvi":ndvi(raw_r,raw_n)})
    _,pub,*_=closest_published(prior[prior.sensor.eq(camera)],values)
    published=np.column_stack((n*(1-pub)/(1+pub),n))
    local_vi=ndvi(*observed.T)
    true_red_on_n=n*(1-local_vi)/(1+local_vi)
    design=np.column_stack((layers[keep],alternative,difference,atmospheric_context,
                            difference[:,None]*atmospheric_context,published[:,0]))
    my_indices=np.full(keep.shape,-1,dtype=int)
    my_indices[keep]=np.arange(keep.sum())
    i,j=np.mgrid[:keep.shape[0],:keep.shape[1]]
    quadrant=(i>=keep.shape[0]//2).astype(int)*2+(j>=keep.shape[1]//2)
    rows=[]
    for k in range(4):
        box=quadrant==k
        receiver=my_indices[keep&box]
        selected=keep&(ndimage.distance_transform_edt(~box,sampling=30)>=600)
        if len(receiver)<100 or not selected.any():
            continue
        rc=thin(selected,8)
        ids=my_indices[rc]
        if len(ids)<30:
            continue
        r1,theta=atmospheric_blend(r,n,difference,atmospheric_context,local_vi,ids,False)
        r2,known=atmospheric_blend(r,n,difference,atmospheric_context,local_vi,ids,True)
        indexed=r[ids]
        response=true_red_on_n[ids]-indexed
        ridge,alpha=regr(design[ids],response,rc,design[receiver])
        gauss_ridge,regularization=same_input_rbf(design[ids],response,rc,design[receiver])
        inputs={
            "official":r[receiver],"published_red":published[receiver,0],
            "ordinary_equal_retrieval_mix":r[receiver]+.5*difference[receiver],
            "ordinary_ridge":r[receiver]+ridge,
            "ordinary_rbf_ridge":r[receiver]+gauss_ridge,
            "neighbor_calibrated_fixed_mix":r1[receiver],
            "neighbor_calibrated_atmosphere_conditional_mix":r2[receiver],
        }
        t=observed[receiver]
        results={}
        for name,red in inputs.items():
            view=np.column_stack((red,n[receiver]))
            correct=ndvi(*np.clip(view,.00005,1).T)
            error=100*abs(float(np.mean(correct>=.6))-float(np.mean(local_vi[receiver]>=.6)))
            results[name]=metrics(view,t)|{"ndvi_above_point6_area_error_percentage_points":error}
        rows.append({"quadrant":k,"receivers":len(receiver),"donors":len(ids),
                     "physical_constant_mix_parameters":theta,"physical_context_mix_parameters":known,
                     "ridge_alpha":alpha,"rbf_alpha":regularization,"scores":results})
    return {"area":match["area"],"day":match["day"],"folds":rows,"equal_fold_average":average([r["scores"] for r in rows])}


def main():
    matched=json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    raw={(p["area"],p["day"]):p for p in scene_inputs()}
    prior=pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    report=[]
    for m in matched:
        if m["status"]!="ok":
            continue
        k=m["area"],m["day"]
        row=test_pair(m,raw[k],prior)
        report.append(row)
        print(k,{name:round(score["ndvi_mae"],6) for name,score in row["equal_fold_average"].items()},flush=True)
    summary=average([r["equal_fold_average"] for r in report if r["folds"]])
    write_json(RESULTS/"same_overpass_atmospheric_blending_development.json",
               {"protocol":"OVERLAP_BLEND_PROTOCOL.md","dates":report,"equal_date":summary})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
