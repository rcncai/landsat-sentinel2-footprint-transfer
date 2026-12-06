"""Additional site-year block sensitivity and serial native-processing benchmarks."""
import sys,tempfile,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from preregister import F
from strong_product import OUT,area as native_area
import joint_test
import conventional

def block_intervals():
    d=pd.read_csv(F/'release_tables/FINAL_DATE_RESULTS.csv');rows=[]
    for cohort,t in [('combined',d),('frozen_external',d[d.cohort=='frozen_external'])]:
        wide=t.pivot(index=['area','day'],columns='method',values='nirv_mae')
        for control in ('HLS','A','G1','G2','B','no_B08_detail','cubic'):
            diff=(wide[control]-wide.path_only).dropna().rename('gain').reset_index();diff['year']=diff.day.str[:4]
            rng=np.random.default_rng(6231);site_draws=[];site_means=[]
            for _,site in diff.groupby('area'):
                blocks=site.groupby('year').gain.agg(['sum','size']).to_numpy()
                draws=rng.integers(0,len(blocks),(25000,len(blocks)));s=blocks[draws].sum(axis=1)
                site_draws.append(s[:,0]/s[:,1]);site_means.append(site.gain.mean())
            sites=np.asarray(site_draws);choose=rng.integers(0,len(sites),(25000,len(sites)))
            paired=sites[choose,np.arange(len(choose))[:,None]].mean(axis=1)
            fixed=np.array(site_means)[choose].mean(axis=1)
            alpha=.05/3 if control in ('G1','G2','B') else .05
            for name,z in [('site_and_whole_year',paired),('resample_whole_sites',fixed)]:
                lo,hi=np.quantile(z,[alpha/2,1-alpha/2])
                rows.append(dict(cohort=cohort,control=control,scheme=name,sites=len(sites),site_years=len(diff[['area','year']].drop_duplicates()),gain=np.mean(site_means),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(F/'strong/calendar_block_sensitivity.csv',index=False)

def timing():
    cases=pd.read_csv(F/'release_tables/FINAL_DATE_RESULTS.csv').query("method=='path_only' and cohort=='development'").sort_values('day').groupby('area').first()
    result=[]
    with tempfile.TemporaryDirectory(dir=F) as scratch:
        dest=Path(scratch);methods=['path_only','parent_SFIM_transfer','ordinary_stack_area','ordinary_stack_cubic']
        for index,(site,row) in enumerate(cases.iterrows()):
            p=OUT/(site+'_'+row.day+'.npz')
            for repeat in range(3):
                for name in np.roll(methods,(repeat+index)%len(methods)):
                    start=time.perf_counter()
                    if name in ('path_only','parent_SFIM_transfer'):
                        func=native_area.native.conserved_sharpen if name=='path_only' else joint_test.parent_modulation
                        with patch.object(joint_test,'T',dest),patch.object(joint_test,'parent_modulation',func):joint_test.one(p)
                    else:
                        with patch.object(conventional,'DEST',dest):conventional.evaluate(p,(name.rsplit('_',1)[1],))
                    result.append(dict(area=site,day=row.day,repeat=repeat+1,method=name,seconds=time.perf_counter()-start))
    pd.DataFrame(result).to_csv(F/'strong/native_processing_cost.csv',index=False)
if __name__=='__main__':
    block_intervals()
    if '--timing' in sys.argv:timing()
