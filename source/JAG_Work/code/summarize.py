import json
from pathlib import Path
import numpy as np
import pandas as pd
from recover import WORK,ROOT,digest

OUT=WORK/'new'; DATA=OUT/'analysis'; DATA.mkdir(exist_ok=True)
MEASURES=['red_mae','nir_mae','ndvi_mae','nirv_mae','red_rmse','nir_rmse','ndvi_rmse','nirv_rmse']
LABEL={'central_uruguay':'Central Uruguay','middle_ebro':'Middle Ebro','riverina':'Riverina','central_sands':'Central Sands','great_hungarian_plain':'Great Hungarian Plain','lethbridge_plain':'Lethbridge Plain','rosario_frontera':'Rosario de la Frontera','san_luis_valley':'San Luis Valley','tifton_coastal_plain':'Tifton Coastal Plain'}


def paired(frame,metric,control,proposal='B'):
    p=frame.pivot(index=['area','day'],columns='method',values=metric)[[control,proposal]].dropna()
    d=p[control]-p[proposal]; rng=np.random.default_rng(96081); groups=[v.to_numpy() for _,v in d.groupby(level='area')]
    rep=np.stack([rng.choice(g,(25000,len(g))).mean(axis=1) for g in groups]); by_date=np.average(rep,axis=0,weights=[len(g) for g in groups])
    labels=rng.integers(len(groups),size=(len(groups),25000)); by_area=np.zeros(25000)
    for slot in labels:
        for k,g in enumerate(groups):
            where=slot==k; by_area[where]+=rng.choice(g,(int(where.sum()),len(g))).mean(axis=1)/len(groups)
    bounds=lambda a:list(np.quantile(a,[.025,.975]));eq=d.groupby(level='area').mean()
    return {'control':control,'tested':proposal,'metric':metric,'dates':len(p),'regions':len(groups),'wins':int((d>0).sum()),'regions_favoring':int((eq>0).sum()),'control_mean':p[control].mean(),'test_mean':p[proposal].mean(),'gain':d.mean(),'pct_gain':100*d.mean()/p[control].mean(),'lo':bounds(by_date)[0],'hi':bounds(by_date)[1],'equal_region_gain':eq.mean(),'equal_region_lo':bounds(by_area)[0],'equal_region_hi':bounds(by_area)[1],'worst_region':eq.idxmin(),'worst_region_gain':eq.min()}


def main():
    ext=OUT/'external_satellite'; scores=[json.loads(p.read_bytes()) for p in sorted((ext/'scored').glob('*.json'))]; folds=pd.DataFrame([r for s in scores if s['state']=='scored' for r in s['folds']]); folds.to_csv(DATA/'external_fold_scores.csv',index=False); daily=folds.groupby(['area','day','method'],as_index=False)[MEASURES].mean(); daily.to_csv(DATA/'external_date_scores.csv',index=False)
    fall=[(s['area'],s['day'],m) for s in scores for m in s.get('fallbacks',[])]; pd.DataFrame(fall,columns=['area','day','original_method_id']).to_csv(DATA/'external_method_fallbacks.csv',index=False)
    controls=['HLS','A','G1','G2','G15','R','local_affine','median_offset','path_only','ratio_only']; original_ids={'G1':'whole_area_visible_30m_displacement','G2':'whole_area_equal_mean_swir1_visible_displacement','G15':'whole_area_identical_estimator_native_15m_pan'}
    def independent(frame,control):
        missing={(a,d) for a,d,m in fall if m==original_ids.get(control)}; return frame[[((a,d) not in missing) for a,d in zip(frame.area,frame.day)]]
    contrasts=[paired(independent(daily,c),m,c) for m in MEASURES for c in controls]; pd.DataFrame(contrasts).to_csv(DATA/'external_paired_contrasts.csv',index=False)
    sites=daily.groupby(['area','method'],as_index=False)[MEASURES].mean(); sites.to_csv(DATA/'external_site_scores.csv',index=False)
    origin=json.loads((WORK/'sources/pair_selection.json').read_bytes()); extra=json.loads((WORK/'sources/additional_pairs.json').read_bytes()); records={}; keys={(s['area'],s['day']):s for s in scores}; intake=[]
    for label,design in [('original',origin),('supplementary',extra)]:
        for area,allrows in design['all_candidates'].items():
            dates={r['day'] for r in design['selected'][area]}
            for r in allrows:
                d=r['day']; row={'cohort':label,'area':area,'day':d,'L30':r['landsat'],'S30':r['sentinel'],'catalogue_gap_min':r['nominated_gap_minutes'],'rank_cloud_sum':r['rank'][0],'selected':d in dates}
                for stage in ('qualify','optical'):
                    p=ext/'status'/f'{area}_{d}_{stage}.json'
                    if p.is_file():
                        z=json.loads(p.read_bytes());row[stage]=z['stage'];row[stage+'_detail']=str(z.get('detail',''))[:360]
                s=keys.get((area,d),{});row.update(final_state=s.get('state',row.get('optical',row.get('qualify','outside_intake'))),pixels=s.get('held_pixels',0),folds=s.get('qualified_quadrants',0)); intake.append(row)
    pd.DataFrame(intake).to_csv(DATA/'recruitment.csv',index=False)
    cohorts=[]
    for name,group in pd.DataFrame(intake).groupby('cohort'):
        take=daily[daily.area.isin(group.area.unique())]
        for c in ['A','HLS','G1','G2']:
            for metric in ('nirv_mae','ndvi_mae'):cohorts.append({'cohort':name,**paired(independent(take,c),metric,c)})
    pd.DataFrame(cohorts).to_csv(DATA/'recruitment_cohort_contrasts.csv',index=False)
    fact=pd.read_csv(OUT/'factorial_and_budget_folds.csv'); core=fact.query('budget==32 and buffer_m==600').groupby(['area','day','method'],as_index=False)[MEASURES].mean(); factors=[paired(core,m,c) for c in ['A','path_only','ratio_only','local_affine','median_offset'] for m in MEASURES]; pd.DataFrame(factors).to_csv(DATA/'historical_factorial_contrasts.csv',index=False)
    budget=fact[fact.method.isin(['A','B'])].groupby(['buffer_m','budget','area','day','method'],as_index=False)[MEASURES].mean(); budget=budget.groupby(['buffer_m','budget','method'],as_index=False).agg(n_dates=('day','count'),nir_mae=('nir_mae','mean'),ndvi_mae=('ndvi_mae','mean'),nirv_mae=('nirv_mae','mean'));budget.to_csv(DATA/'budget_buffer.csv',index=False)
    air=[]; phases=[]
    for f in sorted((OUT/'airborne').glob('*_results.json')):
        r=json.loads(f.read_bytes()); d=r['day']; priority=sorted(p for p in (OUT/'airborne').glob('jag_'+d+'_*_recovery.json') if 'results' in json.loads(p.read_bytes())); r=json.loads(priority[0].read_bytes()) if priority else r; source=json.loads((f.parent/r['receipt']).read_bytes()); fields=r['results'];
        for x in fields['phase_results']:
            for stratum in ('all','vegetation'):
                for method,out in x[stratum].get('estimates',{}).items(): phases.append({'date':d,'dx':x['dx'],'dy':x['dy'],'stratum':stratum,'n':x[stratum]['n'],'method':method,**out['spatial_only_error']})
        allph=pd.DataFrame([p for p in phases if p['date']==d and p['stratum']=='all']); med=allph.groupby('method')[['mae','rmse']].median(); a,b=med.loc['native20_area'],med.loc['conserved_b08_detail']; air.append({'day':d,'source':r['source'],'receipt':r['receipt'],'lat':source['centre_longitude_latitude'][1],'lon':source['centre_longitude_latitude'][0],'coarse_mae':a.mae,'detail_mae':b.mae,'coarse_rmse':a.rmse,'detail_rmse':b.rmse,'pct_gain':100*(1-b.mae/a.mae),**fields['within_parent']})
    pd.DataFrame(air).to_csv(DATA/'new_airborne_fields.csv',index=False);pd.DataFrame(phases).to_csv(DATA/'new_airborne_phases.csv',index=False)
    change=pd.read_csv(OUT/'two_endpoint_changes.csv'); changes=change.groupby(['index','method'],as_index=False).agg(intervals=('mae','count'),mae=('mae','mean'),rmse=('rmse','mean'));changes.to_csv(DATA/'paired_change_overview.csv',index=False)
    print(pd.DataFrame(contrasts).query("metric=='nirv_mae' and control in ['HLS','A','G1','G2','R']")[['control','dates','regions','test_mean','pct_gain','lo','hi','worst_region']].to_string(index=False));print(pd.DataFrame(air)[['day','pct_gain']].to_string(index=False))


if __name__=='__main__': main()
