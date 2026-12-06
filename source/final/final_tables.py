"""Combine the selected model's product and temporal observations with complete recruitment."""
import json
from itertools import pairwise
import numpy as np
import pandas as pd
from preregister import F,ROOT,WORK,sha
from strong_product import OUT,STORE,BASE
from inference import summary,load
import analysis
from factorial import NAMES

D=F/'release_tables';D.mkdir(exist_ok=True)
def write(t,name):t.to_csv(D/name,index=False,float_format='%.16g')
def recruitment():
    f=pd.read_csv(F/'registry/field_eligibility.csv')
    records=[]
    for r in f.itertuples():
        k=r.area+'_'+r.day
        reason=r.status;source='catalogue';stage=reason
        if r.status=='awaiting_authorized_HLS':
            m=json.loads((F/'nasa/mask_states'/(k+'.json')).read_bytes())
            source='paired NASA rasters';stage='no_clear_receiver_or_donors'
            reason=str(m['upper_bounds_per_quadrant'])
            if m['potential']:
                for tag in ('qualify','optical','scored'):
                    p=OUT/(k+'.json') if tag=='scored' else BASE/'status'/(k+'_'+tag+'.json')
                    if not p.is_file():continue
                    o=json.loads(p.read_bytes());stage=o.get('stage',o.get('state'));reason=str(o.get('detail',o.get('fallbacks','')))[:220]
                if stage=='source_error' and 'lacks full native footprint coverage' in reason:stage='C2_native_footprint_failed'
                if stage=='source_error' and 'No independent registration support' in reason:stage='independent_registration_failed'
        records.append(dict(area=r.area,day=r.day,L30=r.L30,S30=r.S30,cohort=r.cohort,rank=r.rank,screen_source=source,initial_state=r.status,final_state=stage,reason=reason,
                            catalogue_gap_min=r.catalogue_gap_min,id_gap_min=r.id_gap_min))
    t=pd.DataFrame(records);write(t,'RECRUITMENT.csv')
    old=pd.read_csv(WORK/'new/analysis/recruitment.csv')
    t['history_stage']='final_extension';old['history_stage']='historical_original'
    write(pd.concat([old,t],ignore_index=True),'S7_CANDIDATE_HISTORY.csv')
    return t
def temporal():
    analysis.OUT=D
    dates={}
    for p in sorted(OUT.glob('*.npz')):
        if not (STORE/p.name).is_file():continue
        v=analysis.endpoint(p,True);s=json.loads(p.with_suffix('.json').read_bytes())
        with np.load(STORE/p.name) as z:
            np.testing.assert_array_equal(v['keys'],z['rows']*160+z['cols'])
            value=analysis.indices(z['prediction'][:,list(z['method']).index('path_only'),:])[:,None,2:]
        v['val']=np.concatenate([v['val'],value],axis=1);v['method'].append('path_only')
        v['unavailable']=set(k for k,code in NAMES.items() if code in s['fallbacks'])
        dates.setdefault(v['area'],[]).append(v)
    old=pd.read_csv(WORK/'new/analysis/external_date_scores.csv')
    historical=set(zip(old.area,old.day))
    allscores=[];logs=[]
    for cohort in ('all_dates','development','frozen_only'):
        for area,group in sorted(dates.items()):
            recs=sorted([v for v in group if cohort=='all_dates' or (((area,v['day']) in historical)==(cohort=='development'))],key=lambda v:v['day'])
            if len(recs)<2:continue
            common=recs[0]['keys']
            for v in recs[1:]:common=np.intersect1d(common,v['keys'])
            for i,(left,right) in enumerate(pairwise(recs)):
                for scope,subset in [('adjacent',None),('all_site_dates',common)]:
                    a,b=left.copy(),right.copy();unavailable=sorted(a['unavailable']|b['unavailable'])
                    if unavailable:
                        for e in (a,b):
                            ids=[j for j,k in enumerate(e['method']) if k not in unavailable]
                            e['val']=e['val'][:,ids];e['method']=[e['method'][j] for j in ids]
                    # Only one archive copy per physical pair and common method set.
                    meta,rows=analysis.interval(a,b,subset,scope,i)
                    label=dict(cohort=cohort,unavailable_controls=','.join(unavailable))
                    logs.append(meta|label);allscores.extend(r|label for r in rows)
    outcomes=pd.DataFrame(allscores);registry=pd.DataFrame(logs)
    assert not registry.duplicated(['cohort','scope','area','first','last']).any()
    write(outcomes,'FINAL_TEMPORAL_RESULTS.csv');write(registry,'EXTERNAL_TEMPORAL_INTERVAL_MANIFEST.csv')
    groups=['cohort','scope','area','index','method']
    write(outcomes.groupby(groups,as_index=False).agg(intervals=('mae','count'),mae=('mae','mean'),rmse=('rmse','mean'),min_days=('days','min'),max_days=('days','max')),'TEMPORAL_REGION_RESULTS.csv')
    tables=[]
    for cohort,group in outcomes.groupby('cohort'):
        # Cluster whole observed site trajectories. Complete pairs for each
        # method prevent an unavailable registration from being treated as equal.
        for method in ('path_only','B','G1','G2'):
            sub=group[group.method.isin([method,'A','HLS'])]
            ids=['scope','area','first','last','index']
            common=sub[sub.method==method][ids].drop_duplicates()
            sub=sub.merge(common,on=ids,validate='many_to_one')
            if sub.empty:continue
            table=analysis.cluster(sub);tables.append(table[table.method==method].assign(cohort=cohort))
    write(pd.concat(tables),'TEMPORAL_CONTRASTS.csv')
def main():
    rec=recruitment();tab,opt=summary();daily=pd.read_csv(F/'strong/date_scores.csv');measure=analysis.MEASURES
    all_=daily.assign(cohort='combined');full=pd.concat([daily,all_])
    write(daily,'FINAL_DATE_RESULTS.csv')
    write(full.groupby(['cohort','area','method'],as_index=False).agg(dates=('day','count'),**{m:(m,'mean') for m in measure}),'FINAL_REGION_RESULTS.csv')
    write(tab,'FINAL_RESULTS.csv');write(opt,'PHYSICAL_FIELDS.csv')
    for cohort in ('development','frozen_external'):
        print(cohort,daily[(daily.method=='path_only')&(daily.cohort==cohort)].groupby('area').size().to_dict(),flush=True)
    temporal()
if __name__=='__main__':main()
