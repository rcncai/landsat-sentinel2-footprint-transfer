"""Time interchangeable fits on fixed donor/receiver pairs, excluding network and shared geometry."""
import json,time,platform
import numpy as np
import pandas as pd
from preregister import F,WORK,ROOT,sha
from strong_product import STORE,BASE,OUT,prepare,fit,estimate_ratio
from factorial import trial
def main():
    rows=[]
    old=pd.read_csv(WORK/'new/analysis/external_date_scores.csv')
    dates=old.groupby('area').day.min()
    for area,day in dates.items():
        stem=area+'_'+day;c=json.loads((BASE/'cases'/(stem+'.json')).read_bytes());g=c['geometry']['offsets'];case=c['case']
        start=time.perf_counter();prep=prepare(case,g['same_pan_at_30m'],'area');shared=time.perf_counter()-start
        raw,truth,grid,zero=prep[:4]
        with np.load(OUT/(stem+'.npz')) as z:
            y,x=z['rows'],z['cols'];quadrants=2*(y>=80)+(x>=80).astype(int);qq=int(np.unique(quadrants)[0]);sel=quadrants==qq
            ties=tuple(np.unique(z['donors'][z['donors'][:,0]==qq,1:],axis=0).T)
        # Preserve the frozen ordering when calibrating.
        from scipy.ndimage import distance_transform_edt
        yy,xx=np.indices(raw.shape[:2]);inside=(2*(yy>=80)+(xx>=80).astype(int))==qq
        oldprep=prepare(case,g[trial.PRIOR.geometry.PAN],'area')
        pts=fit.thin(oldprep[5]&(distance_transform_edt(~inside,sampling=30)>=600),8)
        pick=fit.space_filling_indices(pts,32);requested=tuple(v[pick] for v in pts)
        np.testing.assert_array_equal(np.unique(np.column_stack(requested),axis=0),np.column_stack(ties))
        ties=requested;receiver=np.zeros(raw.shape[:2],bool);receiver[y[sel],x[sel]]=True
        zero=oldprep[3];lbl=truth[ties];w=1/(1+(((zero[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        n,d=prep[10][qq//2];_,_,coarse,atm=prep[6][qq//2]
        def solve(x):return fit.fit(x,atm,ties,receiver,lbl,w)
        def calibrated(tag):
            if tag=='HLS':return raw[receiver].copy()
            if tag=='local_affine':
                p=[]
                for i in range(2):
                    a,b=np.linalg.lstsq(np.c_[raw[ties][:,i],np.ones(32)],lbl[:,i],rcond=None)[0];p.append(raw[receiver][:,i]*a+b)
                return np.column_stack(p).clip(.00005,1.)
            if tag=='companion_only':return solve(coarse).prediction.clip(.00005,1.)
            nfit=solve(n)
            if tag=='B':return fit.predict(solve(d),nfit,solve(coarse))
            branch=estimate_ratio(nfit,nfit,False)[0].clip(.00005,1.)
            return branch if tag=='native_only' else .5*(branch+solve(coarse).prediction.clip(.00005,1.))
        for method in ('HLS','local_affine','companion_only','native_only','path_only','B'):
            calibrated(method)
            for repetition in range(3):
                start=time.perf_counter();prediction=calibrated(method);duration=time.perf_counter()-start
                assert np.isfinite(prediction).all()
                rows.append(dict(area=area,day=day,quadrant=qq,method=method,repeat=repetition+1,seconds=duration,shared_preparation_seconds=shared,receiver_count=int(sel.sum()),l30_donors=0 if method=='HLS' else 32))
    pd.DataFrame(rows).to_csv(F/'strong/compute_cost.csv',index=False)
    print(pd.DataFrame(rows).groupby('method').seconds.median().to_string())
if __name__=='__main__':main()
