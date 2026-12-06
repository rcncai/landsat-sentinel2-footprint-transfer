"""Hold the exact scored receivers and donors fixed when interchanging components."""
import json
import sys
import time
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from rasterio.enums import Resampling
from preregister import F,ROOT,WORK,sha
sys.path.insert(0,str(WORK/'code'))
from factorial import area,fit,scores,estimate_ratio
from score_external import BASE,OUT

STORE=F/'strong/product'
STORE.mkdir(parents=True,exist_ok=True)
def prepare(case,directions,kernel):
    if kernel=='area':return area.prepare_transfer(case,directions)
    standard=area.area_footprint
    remap=area.remap
    alg=getattr(Resampling,kernel)
    def resolve(*args):
        return remap(*args[:-1],alg if args[-1]==Resampling.average else args[-1])
    def footprint(*args):
        with patch.object(area,'remap',resolve):return standard(*args)
    with patch.object(area,'area_footprint',footprint):return area.prepare_transfer(case,directions)
def process(path):
    date_id=path.stem
    r=json.loads((BASE/'cases'/(date_id+'.json')).read_bytes())
    case,geo=r['case'],r['geometry']
    state=json.loads(path.with_suffix('.json').read_bytes())
    if state['state']!='scored':return
    with np.load(path) as z:
        yy,xx=z['rows'],z['cols']; target=z['target']; donors=z['donors']; official=z['prediction']; codes=list(z['method'])
    qid=2*(yy>=80)+(xx>=80).astype(int)
    dir=geo['offsets']['same_pan_at_30m']
    records=[]; time_rows=[]; saved={}
    def collect(k,v,mask,q,n,b,elapsed):
        assert np.isfinite(v).all(),(date_id,k)
        sc=scores(v,target[mask]);rec=dict(area=case['area'],day=case['day'],quadrant=int(q),method=k,pixels=int(mask.sum()),budget=n,buffer_m=b,**sc)
        records.append(rec)
        if (n,b)==(32,600):
            if k not in saved:saved[k]=np.full_like(target,np.nan)
            saved[k][mask]=v
            if k in ('path_only','B'):
                ref=next(item for item in state['folds'] if item['quadrant']==q and item['method']==k)
                np.testing.assert_allclose([sc[c] for c in sc],[ref[c] for c in sc],atol=2e-11,rtol=0)
        time_rows.append(dict(area=case['area'],day=case['day'],method=k,quadrant=int(q),budget=n,buffer_m=b,stage='evaluation_including_calibration',seconds=elapsed))
    from factorial import trial
    original=area.prepare_transfer(case,geo['offsets'][trial.PRIOR.geometry.PAN])
    raw,truth,frame,zero,_,common=original[:6]; y,x=np.indices(common.shape); part=2*(y>=80)+(x>=80).astype(int)
    np.testing.assert_array_equal(target,truth[yy,xx])
    for algorithm in ('area','bilinear','cubic'):
        begin=time.perf_counter();prep=prepare(case,dir,algorithm)
        time_rows.append(dict(area=case['area'],day=case['day'],method=algorithm,quadrant=-1,budget=0,buffer_m=0,stage='shared_source_preparation_one_date',seconds=time.perf_counter()-begin))
        for q in np.unique(qid):
            sel=qid==q; receiver=common&(part==q)
            np.testing.assert_array_equal(np.array(np.where(receiver)).T,np.column_stack((yy[sel],xx[sel])))
            _,_,coarse,atm=prep[6][q//2]; native,direct=prep[10][q//2]
            distance=distance_transform_edt(part!=q,sampling=30.)
            settings=[(32,600)]
            if algorithm=='area':
                settings += [(n,b) for n in (16,32,64) for b in (300,600,900) if (n,b)!=(32,600)]
            for n,b in settings:
                anchored=fit.thin(common&(distance>=b),8)
                if len(anchored[0])<n:continue
                ids=fit.space_filling_indices(anchored,n); ties=tuple(v[ids] for v in anchored)
                assert distance[ties].min()>=b and not receiver[ties].any()
                if (n,b)==(32,600):
                    expected=np.unique(donors[donors[:,0]==q,1:],axis=0)
                    np.testing.assert_array_equal(np.unique(np.column_stack(ties),axis=0),expected)
                labels=truth[ties];weights=1/(1+(((zero[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
                base=time.perf_counter()
                a=fit.fit(native,atm,ties,receiver,labels,weights)
                c=fit.fit(coarse,atm,ties,receiver,labels,weights)
                branch=estimate_ratio(a,a,False)[0].clip(.00005,1.)
                companion=c.prediction.clip(.00005,1.)
                prediction=.5*(branch+companion)
                collect('path_only' if algorithm=='area' else algorithm,prediction,sel,q,n,b,time.perf_counter()-base)
                if algorithm!='area' or (n,b)!=(32,600):continue
                z=fit.fit(direct,atm,ties,receiver,labels,weights)
                alternatives={
                    'B':lambda:fit.predict(z,a,c),
                    'native_only':lambda:branch,'companion_only':lambda:companion,
                    'no_B08_detail':lambda:.5*(estimate_ratio(z,z,False)[0].clip(.00005,1.)+companion),
                    'no_donor_fit':lambda:.5*(native[receiver].clip(.00005,1.)+coarse[receiver].clip(.00005,1.)),
                }
                for k,fn in alternatives.items():
                    tick=time.perf_counter();v=fn();collect(k,v,sel,q,n,b,time.perf_counter()-tick)
    keys=list(saved);arr=np.stack([saved[k] for k in keys],axis=1);assert np.isfinite(arr).all()
    np.savez_compressed(STORE/(date_id+'.npz'),rows=yy,cols=xx,method=keys,prediction=arr)
    pd.DataFrame(records).to_csv(STORE/(date_id+'_folds.csv'),index=False)
    pd.DataFrame(time_rows).to_csv(STORE/(date_id+'_timing.csv'),index=False)
    print(date_id,len(yy),len(records),flush=True)
def main(which):
    old=pd.read_csv(WORK/'new/analysis/external_date_scores.csv')[['area','day']].drop_duplicates()
    old_ids={a+'_'+d for a,d in old.itertuples(index=False)}
    assert len(old_ids)==17
    if which=='blind':assert (F/'strong/SELECTION_LOCK.json').exists()
    for p in sorted(OUT.glob('*.npz')):
        if (p.stem in old_ids)==(which=='development') and not (STORE/(p.stem+'_timing.csv')).exists():process(p)
if __name__=='__main__':main(sys.argv[1])
