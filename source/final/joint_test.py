"""End-to-end mature optical substitution and conditional cross-endpoint challenge."""
import json,sys,time
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from rasterio.enums import Resampling
from preregister import F,ROOT,WORK,sha
from strong_product import area,prepare,fit,scores,estimate_ratio,OUT,BASE,STORE
from factorial import trial
from inference import compare
T=F/'strong/end_to_end';T.mkdir(exist_ok=True)
def parent_modulation(wide,wg,narrow,ng):
    # Use low-resolution intensity normalization first, then inject the
    # dimensionless modulation into the independent narrow-band parent.
    low=area.remap(wide,wg[1],wg[2],*ng,Resampling.average)
    use=(low>.03)&(narrow>.03)&np.isfinite(low+narrow)
    low10=area.remap(np.where(use,low,np.nan),ng[1],ng[2],*wg,Resampling.nearest)
    parent=area.remap(np.where(use,narrow,np.nan),ng[1],ng[2],*wg,Resampling.nearest)
    mod=wide/low10
    recon=parent*mod
    checked=area.remap(recon,wg[1],wg[2],*ng,Resampling.average)
    valid=use&np.isfinite(checked);err=float(np.max(abs(checked[valid]-narrow[valid])))
    assert err<=1e-6
    return recon,dict(actual_native_support_cells=int(valid.sum()),max_20m_recombination_error=err)
def one(path):
    started=time.perf_counter();rec=json.loads((BASE/'cases'/(path.stem+'.json')).read_bytes());case,g=rec['case'],rec['geometry']['offsets']
    with np.load(path) as z,np.load(STORE/path.name) as e:
        y,x,truth,donors=z['rows'],z['cols'],z['target'],z['donors'];exact=e['prediction'][:,e['method'].tolist().index('path_only')]
    old=prepare(case,g[trial.PRIOR.geometry.PAN],'area')
    with patch.object(area.native,'conserved_sharpen',parent_modulation):
        alt=prepare(case,g['same_pan_at_30m'],'area')
    raw,labels,grid,zero,_,mask=old[:6];yy,xx=np.indices(mask.shape);partition=2*(yy>=80)+(xx>=80).astype(int)
    qids=partition[y,x];rows=[];complete=np.empty_like(exact)
    for q in np.unique(qids):
        sel=qids==q;recv=mask&(partition==q);pts=fit.thin(mask&(distance_transform_edt(partition!=q,sampling=30)>=600),8)
        order=fit.space_filling_indices(pts,32);ties=tuple(v[order] for v in pts)
        np.testing.assert_array_equal(np.unique(np.column_stack(ties),axis=0),np.unique(donors[donors[:,0]==q,1:],axis=0))
        np.testing.assert_array_equal(np.column_stack(np.where(recv)),np.column_stack((y[sel],x[sel])))
        w=1/(1+(((zero[ties]-raw[ties])/[.003,.010])**2).mean(1))
        n=alt[10][q//2][0];_,_,s,atm=alt[6][q//2]
        native=fit.fit(n,atm,ties,recv,labels[ties],w);coarse=fit.fit(s,atm,ties,recv,labels[ties],w)
        estimate=.5*(estimate_ratio(native,native,False)[0].clip(.00005,1.)+coarse.prediction.clip(.00005,1.))
        complete[sel]=estimate;delta=abs(estimate-exact[sel])
        rows.append(dict(area=case['area'],day=case['day'],quadrant=int(q),method='parent_SFIM_transfer',n=int(sel.sum()),max_abs_band_difference=float(delta.max()),mean_abs_band_difference=float(delta.mean()),**scores(estimate,truth[sel])))
    assert np.isfinite(complete).all()
    pd.DataFrame(rows).to_csv(T/(path.stem+'.csv'),index=False)
    print(path.stem,max(i['max_abs_band_difference'] for i in rows),flush=True)
def combine():
    rows=pd.concat([pd.read_csv(p) for p in sorted(T.glob('*.csv'))])
    d=F/'release_tables';prod=pd.read_csv(d/'FINAL_DATE_RESULTS.csv')
    selected=prod[prod.method=='path_only'];daily=rows.groupby(['area','day','method'],as_index=False).nirv_mae.mean()
    daily=daily.merge(selected[['area','day','cohort']],on=['area','day'],validate='one_to_one')
    assert len(daily)==len(selected)
    obs=pd.concat([selected,daily]);obs=pd.concat([obs,obs.assign(cohort='combined')])
    gain=pd.DataFrame([dict(cohort=c,**compare(g,'path_only','parent_SFIM_transfer')) for c,g in obs.groupby('cohort')])
    gain.to_csv(F/'strong/parent_SFIM_contrasts.csv',index=False)
    opt=pd.read_csv(d/'PHYSICAL_FIELDS.csv');s=opt[opt.cohort=='frozen_external'].pivot(index=['field','stratum'],columns='method',values='median_mae')
    tests=pd.read_csv(F/'strong/additional_control_contrasts.csv')
    choice={'parent_SFIM_transfer':'parent_SFIM','reduced_HP':'additive_HP','reduced_local_regression':'local_regression','no_B08_detail':'coarse_area','ordinary_stack_area':'parent_SFIM','ordinary_stack_cubic':'parent_SFIM'}
    tests=pd.concat([tests,gain,pd.read_csv(d/'FINAL_RESULTS.csv')]);out=[]
    for product,physical in choice.items():
        r=tests[(tests.cohort=='frozen_external')&(tests.tested=='path_only')&(tests.control==product)].iloc[0]
        for condition in s.index.get_level_values('stratum').unique():
            ss=s.xs(condition,level='stratum');g=1-ss.ratio/ss[physical]
            out.append(dict(product_control=product,optical_control=physical,condition=condition,fields=len(ss),min_field_relative_gain=g.min(),max_field_relative_gain=g.max(),fields_exceed_5pct=int((g>.05).sum()),frozen_product_regions=r.regions,frozen_product_dates=r.dates,product_gain=r.gain,product_lo=r.lo,product_hi=r.hi,product_test=r['criterion_0.0002'],
            both_practical_gates_pass=bool((g>.05).all() and r.lo>.0002 and r.win_regions==r.regions),max_abs_satellite_band_difference=float(rows.max_abs_band_difference.max()) if product=='parent_SFIM_transfer' else float('nan')))
    pd.DataFrame(out).to_csv(d/'JOINT_ENDPOINT_CHALLENGE.csv',index=False)
def main():
    if sys.argv[1]=='combine':return combine()
    shard=int(sys.argv[1]);count=int(sys.argv[2])
    for p in sorted(OUT.glob('*.npz'))[shard::count]:
        if (STORE/(p.stem+'_timing.csv')).exists() and not (T/(p.stem+'.csv')).exists():one(p)
if __name__=='__main__':main()
