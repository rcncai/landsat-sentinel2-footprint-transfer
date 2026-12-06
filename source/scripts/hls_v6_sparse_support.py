"""Compare calibrated HLS sampling when only a few optical ties are available."""

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

from hls_v5_bandpass import ndvi
from hls_v6_overlap_transfer import metrics
from hls_v6_spectral_shape import linear_fit


BUDGETS = (8,16,32)
ALPHAS = (.01,.1,.7,2.,8.)


def space_filling_indices(rc,maximum):
    coords=np.array(rc).T.astype(float)
    center=coords.mean(axis=0)
    first=int(np.argmin(np.sum((coords-center)**2,axis=1)))
    chosen=[first]
    closest=np.sum((coords-coords[first])**2,axis=1)
    closest[first]=-1
    for _ in range(1,min(len(coords),maximum)):
        next_item=int(np.argmax(closest))
        chosen.append(next_item)
        closest=np.minimum(closest,np.sum((coords-coords[next_item])**2,axis=1))
        closest[next_item]=-1
    return np.array(chosen)


def tuned_offset(donor_x,holdout_x,donor_truth,source_base,target_base):
    error=donor_truth-source_base
    n=len(error)
    # The held-out donor folds are identical across all treatments.
    fold=np.arange(n)%4

    def row_predict(training,test,alpha):
        return np.column_stack([linear_fit(donor_x[training],error[training,b],alpha)(test) for b in (0,1)])

    def score(alpha):
        costs=[]
        for k in range(4):
            keep=fold==k
            estimate=np.clip(source_base[keep]+row_predict(~keep,donor_x[keep],alpha),1e-5,1)
            actual=donor_truth[keep]
            costs.append(np.mean(abs(ndvi(*actual.T)-ndvi(*estimate.T))))
        return float(np.mean(costs))

    optimum=min(ALPHAS,key=score)
    allrows=np.ones(n,dtype=bool)
    return target_base+row_predict(allrows,holdout_x,optimum)


def stable_mean(source,weight):
    # Offset estimation uses the same physical support for ties with a consistent subpixel footprint.
    center=np.median(source,axis=0)
    scale=np.maximum(np.median(abs(source-center),axis=0),[.0015,.003])
    reduced=np.minimum(1,2.5*scale/(abs(source-center)+1e-9))
    weight=weight[:,None]*reduced
    return (weight*source).sum(axis=0)/weight.sum(axis=0)


def area_stats(estimate,truth):
    corrected=ndvi(*np.clip(estimate,.00005,1).T)
    reference=ndvi(*truth.T)
    return metrics(estimate,truth)|{
        "ndvi_above_point6_area_error_percentage_points":100*abs(float(np.mean(corrected>=.6))-float(np.mean(reference>=.6)))}


def tuned_kernel(donor_x,holdout_x,donor_truth,source_base,target_base):
    target=donor_truth-source_base
    n=len(target)
    folds=np.arange(n)%4

    def predict(train,to,alpha):
        norm=StandardScaler().fit(donor_x[train])
        x=norm.transform(donor_x[train])
        z=target[train].mean(axis=0)
        fitted=KernelRidge(alpha=alpha,kernel="rbf",gamma=1/donor_x.shape[1])
        fitted.fit(x,target[train]-z)
        return fitted.predict(norm.transform(to))+z

    def compare(alpha):
        values=[]
        for i in range(4):
            f=folds==i
            r=np.clip(source_base[f]+predict(~f,donor_x[f],alpha),1e-5,1)
            values.append(np.mean(abs(ndvi(*r.T)-ndvi(*donor_truth[f].T))))
        return float(np.mean(values))

    best=min((.03,.2,1.,5.),key=compare)
    return target_base+predict(np.ones(n,dtype=bool),holdout_x,best)


def estimate_supports(receiver,donors,coordinates,donor_truth,official,physical,inputs,augmented,published,
                      budgets=BUDGETS):
    if not np.all(np.isfinite(donor_truth)) or len(donor_truth)!=len(donors):
        raise ValueError("Calibration requires clear Landsat labels only at independent donor coordinates")
    if np.intersect1d(receiver,donors).size:
        raise ValueError("Any receiver label outside its permitted scope")
    queue=space_filling_indices(coordinates,max(budgets))
    simple=np.column_stack((official,physical-official))
    outcomes={}
    for n in budgets:
        if len(queue)<n:
            continue
        chosen=queue[:n]
        idx=donors[chosen]
        labels=donor_truth[chosen]
        delta=physical[idx]-official[idx]
        strength=1/(1+((delta/[.003,.010])**2).mean(axis=1))
        uniform=np.ones(n)
        outcomes[str(n)]={
            "official":official[receiver],"published_red":published[receiver],
            "native_support_without_donors":physical[receiver],
            "ordinary_low_sample_offset":official[receiver]+stable_mean(labels-official[idx],uniform),
            "ordinary_offset_on_native_support":physical[receiver]+stable_mean(labels-physical[idx],uniform),
            "support_prior_with_reliability_weighted_offsets":physical[receiver]+stable_mean(labels-physical[idx],strength),
            "ordinary_ridge":tuned_offset(inputs[idx],inputs[receiver],labels,official[idx],official[receiver]),
            "ordinary_ridge_same_native_info":tuned_offset(augmented[idx],augmented[receiver],labels,official[idx],official[receiver]),
            "ordinary_learned_native_grid_scaling":tuned_offset(simple[idx],simple[receiver],labels,official[idx],official[receiver]),
            "ordinary_kernel_same_native_info":tuned_kernel(augmented[idx],augmented[receiver],labels,official[idx],official[receiver]),
            "native_support_prior_then_same_ridge":tuned_offset(augmented[idx],augmented[receiver],labels,physical[idx],physical[receiver]),
        }
    return outcomes


def compare_supports(receiver,donors,coordinates,truth,official,physical,inputs,augmented,published):
    scored=estimate_supports(receiver,donors,coordinates,truth[donors],official,physical,inputs,augmented,published)
    return {n:{name:area_stats(arr,truth[receiver]) for name,arr in values.items()} for n,values in scored.items()}
