"""Recompute paired product statistics and two-observed-endpoint change errors offline."""
import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.ndimage import distance_transform_edt

F=Path(__file__).resolve().parent
ROOT=F.parent
WORK=ROOT/'JAG_Work'
SCORED=WORK/'new/external_satellite/scored'
OUT=F/'results'
sys.path.insert(0,str(WORK/'code'))
from summarize import MEASURES, paired

def hashed(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(frame,name):
    frame.to_csv(OUT/name,index=False,float_format='%.16g',lineterminator='\n')

def indices(values):
    red,nir=values[...,0],values[...,1]
    ndvi=(nir-red)/(nir+red)
    assert np.isfinite(ndvi).all()
    return np.stack((red,nir,ndvi,ndvi*nir),axis=-1)

def endpoint(path,allow_optional_fallback=False):
    with np.load(path,allow_pickle=False) as z:
        row,col=z['rows'],z['cols']; methods=z['method'].tolist()
        truth,pred=z['target'],z['prediction']; a,b,c,d,e,f=z['transform']
        assert a==30 and e==-30 and b==d==0
        xx=np.floor((a*(col+.5)+c)/30).astype(np.int64)
        yy=np.floor((e*(row+.5)+f)/30).astype(np.int64)
        # Local row and column indices are unique only within the verified common grid.
        keys=row*160+col
        assert len(np.unique(keys))==len(keys) and np.all((keys>=0)&(keys<160**2))
        bands=indices(np.concatenate((truth[:,None,:],pred),axis=1))
        state=json.loads(path.with_suffix('.json').read_bytes())
        assert state['state']=='scored' and (allow_optional_fallback or not state['fallbacks'])
        part=2*(row>=80)+(col>=80).astype(int)
        yy0,xx0=np.indices((160,160))
        for q in np.unique(part):
            donors=np.unique(z['donors'][z['donors'][:,0]==q,1:],axis=0)
            assert len(donors)==32
            mask=(2*(yy0>=80)+(xx0>=80).astype(int))==q
            assert distance_transform_edt(~mask,sampling=30)[tuple(donors.T)].min()>=600
            dif=bands[part==q,1:]-bands[part==q,:1]
            for k,method in enumerate(methods):
                old=next(r for r in state['folds'] if r['method']==method and r['quadrant']==q)
                scores=np.r_[np.abs(dif[:,k]).mean(axis=0),np.sqrt((dif[:,k]**2).mean(axis=0))]
                np.testing.assert_allclose(scores,[old[m] for m in MEASURES],atol=2e-12,rtol=0)
        return dict(day=state['day'],area=state['area'],keys=keys,xy=np.column_stack((xx,yy)),
                    transform=z['transform'],crs=CRS.from_wkt(z['crs'].item()),val=bands[:,:,2:],
                    method=['L30',*methods],l30=state['l30'],s30=state['s30'])

def interval(first,last,mask,scope,ordinal):
    np.testing.assert_allclose(first['transform'],last['transform'],atol=1e-6,rtol=0)
    # HLS writers vary the WKT spelling. Test actual coordinates at all four
    # corners, exactly as the frozen historical two-endpoint operator does.
    x,y=first['transform'][[2,5]]
    probe=np.array([[x,y],[x+4800,y],[x,y-4800],[x+4800,y-4800]])
    tr=Transformer.from_crs(first['crs'],last['crs'],always_xy=True)
    np.testing.assert_allclose(np.column_stack(tr.transform(*probe.T)),probe,rtol=0,atol=1e-6)
    assert first['method']==last['method']
    keys,i,j=np.intersect1d(first['keys'],last['keys'],return_indices=True,assume_unique=True)
    select=np.isin(keys,mask) if mask is not None else np.ones(len(keys),dtype=bool)
    i,j,keys=i[select],j[select],keys[select]
    xy=first['xy'][i]; np.testing.assert_array_equal(xy,last['xy'][j])
    cells,grp,counts=np.unique(xy//3,axis=0,return_inverse=True,return_counts=True)
    keep=counts>=6
    area,day,lastday=first['area'],first['day'],last['day']
    days=(pd.Timestamp(lastday)-pd.Timestamp(day)).days
    meta=dict(scope=scope,area=area,first=day,last=lastday,days=days,sequence=ordinal,
              first_L30=first['l30'],last_L30=last['l30'],first_S30=first['s30'],last_S30=last['s30'],
              common_pixels=len(keys),pixels=int(counts[keep].sum()),cells_90m=int(keep.sum()),
              short_same_year=days<=60 and day[:4]==lastday[:4],observed_range=25<=days<=160,
              state='scored' if keep.any() else 'no_90m_cell_with_six_common_members')
    if not keep.any():return meta,[]
    vals=last['val'][j]-first['val'][i]
    delta=np.empty((keep.sum(),vals.shape[1],2))
    for method in range(vals.shape[1]):
        for index in range(2):
            delta[:,method,index]=(np.bincount(grp,weights=vals[:,method,index])/counts)[keep]
    if scope=='adjacent':
        loc=OUT/'interval_arrays'/f'{area}_{day}_{lastday}.npz';loc.parent.mkdir(exist_ok=True)
        np.savez_compressed(loc,common_cell_xy=cells[keep],member_xy=xy[keep[grp]],member_counts=counts[keep],
                            delta=delta,method=first['method'],index=['NDVI','NIRv'])
    results=[]
    for k,method in enumerate(first['method'][1:],1):
        for n,index in enumerate(('NDVI','NIRv')):
            err=delta[:,k,n]-delta[:,0,n]
            results.append(dict(meta,index=index,method=method,mae=np.abs(err).mean(),rmse=np.sqrt((err**2).mean()),
                                direction_disagreement=(np.sign(delta[:,k,n])!=np.sign(delta[:,0,n])).mean()))
    return meta,results

def cluster(frame):
    output=[]
    for (scope,index),table in frame.groupby(['scope','index']):
        subsets={'all':table}
        if scope=='adjacent':
            subsets.update(short_same_year=table[table.short_same_year],original_observed_range=table[table.observed_range],
                           at_least_two_cells=table[table.cells_90m>=2],disjoint_from_first=table[table.sequence%2==0])
        for subset,t in subsets.items():
            if t.empty:continue
            for metric in ('mae','rmse'):
                wide=t.pivot(index=['area','first','last'],columns='method',values=metric)
                rng=np.random.default_rng(96081)
                by=wide.groupby(level='area'); counts=by.size().to_numpy(); means=by.mean()
                draw=rng.integers(len(counts),size=(25000,len(counts)))
                for method in wide:
                    for control in ('HLS','A'):
                        if control==method:continue
                        dif=wide[control]-wide[method]; gain=(means[control]-means[method]).to_numpy()
                        for weight in ('interval','region'):
                            w=counts if weight=='interval' else np.ones(len(counts))
                            val=np.average(gain,weights=w)
                            series=(gain[draw]*w[draw]).sum(axis=1)/w[draw].sum(axis=1)
                            lo,hi=np.quantile(series,[.025,.975]); comp=np.average(means[control],weights=w)
                            output.append(dict(scope=scope,subset=subset,index=index,metric=metric,weight=weight,
                                               method=method,control=control,intervals=len(dif),regions=len(counts),
                                               mean=np.average(means[method],weights=w),control_mean=comp,gain=val,
                                               pct_gain=100*val/comp,lo=lo,hi=hi,wins=int((dif>0).sum()),
                                               losses=int((dif<0).sum()),ties=int((dif==0).sum()),region_wins=int((gain>0).sum())))
    return pd.DataFrame(output)

def product():
    data=WORK/'new/analysis'
    old=pd.read_csv(data/'external_date_scores.csv')
    keys=set(old.area+'_'+old.day)
    folds=pd.concat([pd.DataFrame(s['folds']) for p in sorted(SCORED.glob('*.json')) if p.stem in keys and (s:=json.loads(p.read_bytes()))['state']=='scored'])
    daily=folds.groupby(['area','day','method'],as_index=False)[MEASURES].mean()
    merged=old.merge(daily,on=['area','day','method'],validate='one_to_one',suffixes=('_old',''))
    assert len(merged)==len(old)==len(daily)
    for m in MEASURES:np.testing.assert_allclose(merged[m],merged[m+'_old'],atol=1e-14,rtol=0)
    write(daily,'FINAL_DATE_RESULTS.csv')
    write(daily.groupby(['area','method'],as_index=False).agg(dates=('day','count'),**{m:(m,'mean') for m in MEASURES}),'FINAL_REGION_RESULTS.csv')
    contrasts=pd.DataFrame([paired(daily,m,c) for m in MEASURES for c in sorted(set(daily.method)-{'B'})])
    expected=pd.read_csv(data/'external_paired_contrasts.csv').sort_values(['metric','control']).reset_index(drop=True)
    result=contrasts.sort_values(['metric','control']).reset_index(drop=True)
    for m in result.select_dtypes('number'):np.testing.assert_allclose(result[m],expected[m],rtol=0,atol=1e-10)
    write(result,'FINAL_RESULTS.csv')
    sensitivity=[]
    for area in sorted(daily.area.unique()):
        for c in ('A','HLS','G1','G2'):
            for m in ('ndvi_mae','nirv_mae'):
                sensitivity.append(dict(excluded=area,**paired(daily[daily.area!=area],m,c)))
    write(pd.DataFrame(sensitivity),'PRODUCT_LEAVE_ONE_REGION_OUT.csv')

def main():
    assert (F/'registry/PROTOCOL_FREEZE.json').exists();OUT.mkdir(exist_ok=True)
    product(); manifests=[];scores=[]
    series={}
    original=pd.read_csv(WORK/'new/analysis/external_date_scores.csv')
    keys=set(original.area+'_'+original.day)
    for p in sorted(SCORED.glob('*.npz')):
        if p.stem not in keys:continue
        e=endpoint(p);series.setdefault(e['area'],[]).append(e)
    for area,records in sorted(series.items()):
        records.sort(key=lambda r:r['day'])
        common=records[0]['keys']
        for r in records[1:]:common=np.intersect1d(common,r['keys'])
        for seq,(a,b) in enumerate(pairwise(records)):
            for scope,mask in [('adjacent',None),('all_site_dates',common)]:
                meta,res=interval(a,b,mask,scope,seq);manifests.append(meta);scores.extend(res)
    data=pd.DataFrame(scores);man=pd.DataFrame(manifests)
    assert not man.duplicated(['scope','area','first','last']).any()
    write(man,'EXTERNAL_TEMPORAL_INTERVAL_MANIFEST.csv');write(data,'FINAL_TEMPORAL_RESULTS.csv')
    summaries=cluster(data);write(summaries,'TEMPORAL_PAIRED_CONTRASTS.csv')
    regions=data.groupby(['scope','area','index','method'],as_index=False).agg(intervals=('mae','count'),mae=('mae','mean'),rmse=('rmse','mean'),min_days=('days','min'),max_days=('days','max'))
    write(regions,'TEMPORAL_REGION_RESULTS.csv')
    print(summaries.query("scope=='adjacent' and subset=='all' and index=='NIRv' and metric=='mae' and method=='B'")[['weight','control','intervals','regions','mean','pct_gain','lo','hi','wins','losses','region_wins']].to_string(index=False))
if __name__=='__main__':main()
