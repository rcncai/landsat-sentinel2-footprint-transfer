"""Exploratory end-to-end comparator built from conventional operations.

Fit one local ridge per output band. Select its penalty by donor-only analytic
leave-one-out residuals. Each method has access to the same source images,
32 labels, held-out receivers and 600 m exclusion as the frozen transfer.
"""
import json
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from strong_product import BASE, OUT, STORE, area, prepare, fit, scores
from joint_test import parent_modulation
from factorial import trial
from preregister import F
DEST=F/'strong/conventional'
DEST.mkdir(exist_ok=True)

def ordinary_ridge(x,y,receiver):
    center=x.mean(0);scale=x.std(0)
    scale=np.where(scale>1e-8,scale,1.)
    z=(x-center)/scale
    u,s,vh=np.linalg.svd(z,full_matrices=False)
    target=y-y.mean()
    projected=u.T@target
    contenders=[]
    for penalty in (0.01,0.1,1.,10.,100.):
        h=s*s/(s*s+penalty)
        residual=target-u@(h*projected)
        diagonal=1./len(y)+(u*u)@h
        contenders.append(float(np.mean((residual/(1-diagonal))**2)))
    alpha=(0.01,0.1,1.,10.,100.)[int(np.argmin(contenders))]
    coef=vh.T@((s/(s*s+alpha))*projected)
    return y.mean()+(receiver-center)/scale@coef,alpha

def evaluate(path,kernels=('area','cubic')):
    rec=json.loads((BASE/'cases'/(path.stem+'.json')).read_bytes())
    geometry=rec['geometry']['offsets'];case=rec['case']
    state=json.loads(path.with_suffix('.json').read_bytes())
    if 'whole_area_visible_30m_displacement' in state['fallbacks']:
        return
    old=prepare(case,geometry[trial.PRIOR.geometry.PAN],'area')
    raw,truth,_,_,_,mask=old[:6]
    with np.load(path) as z:
        y,x,t,donors=z['rows'],z['cols'],z['target'],z['donors']
    yy,xx=np.indices(mask.shape);partition=2*(yy>=80)+(xx>=80).astype(int)
    qid=partition[y,x];rows=[];all_predictions=[]
    for kernel in kernels:
        with patch.object(area.native,'conserved_sharpen',parent_modulation):
            transformed=prepare(case,geometry['native_30m_visible_geometry'],kernel)
        predicted=np.empty_like(t)
        for q in np.unique(qid):
            recv=mask&(partition==q);sel=qid==q;distance=distance_transform_edt(partition!=q,sampling=30.)
            pool=fit.thin(mask&(distance>=600),8);order=fit.space_filling_indices(pool,32);don=tuple(a[order] for a in pool)
            np.testing.assert_array_equal(np.unique(np.column_stack(don),axis=0),np.unique(donors[donors[:,0]==q,1:],axis=0))
            np.testing.assert_array_equal(np.column_stack(np.where(recv)),np.column_stack((y[sel],x[sel])))
            _,_,comp,_=transformed[6][q//2];native,direct=transformed[10][q//2]
            center=.5*(native+comp)
            features=np.concatenate((native,direct,comp,raw),axis=-1)
            xd=features[don];xr=features[recv];rd=truth[don]-center[don];estimate=center[recv].copy();penalties=[]
            assert np.isfinite(xd).all() and np.isfinite(xr).all()
            for k in (0,1):
                correction,penalty=ordinary_ridge(xd,rd[:,k],xr);estimate[:,k]+=correction;penalties.append(penalty)
            predicted[sel]=np.clip(estimate,.00005,1)
            rows.append(dict(area=case['area'],day=case['day'],quadrant=int(q),method='ordinary_stack_'+kernel,pixels=int(sel.sum()),red_penalty=penalties[0],nir_penalty=penalties[1],**scores(predicted[sel],t[sel])))
        all_predictions.append(predicted)
    pd.DataFrame(rows).to_csv(DEST/(path.stem+'.csv'),index=False)
    np.savez_compressed(DEST/path.name,rows=y,cols=x,prediction=np.stack(all_predictions,axis=1),methods=['ordinary_stack_'+k for k in kernels])

def main():
    for p in sorted(OUT.glob('*.npz'))[int(sys.argv[1])::int(sys.argv[2])]:
        if (STORE/(p.stem+'_timing.csv')).exists() and not (DEST/(p.stem+'.csv')).exists():evaluate(p)
if __name__=='__main__':main()
