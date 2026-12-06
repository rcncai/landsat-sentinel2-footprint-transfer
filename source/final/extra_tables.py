import json
import pandas as pd
from preregister import F,WORK,ROOT,sha
from inference import compare
from final_tables import D
def main():
    recorded=pd.read_csv(D/'FINAL_DATE_RESULTS.csv')
    d=F/'strong'
    ext=pd.concat([pd.read_csv(p) for folder in ('substitutions','conventional') for p in sorted((d/folder).glob('*.csv'))])
    cols=['red_mae','nir_mae','ndvi_mae','nirv_mae','red_rmse','nir_rmse','ndvi_rmse','nirv_rmse']
    sub=ext.groupby(['area','day','method'],as_index=False)[cols].mean()
    subsets=recorded[['area','day','cohort']].drop_duplicates()
    sub=sub.merge(subsets,on=['area','day'],validate='many_to_one')
    sub.to_csv(d/'additional_control_dates.csv',index=False)
    primary=recorded[recorded.method=='path_only']
    both=pd.concat([primary,sub]);both=pd.concat([both,both.assign(cohort='combined')])
    rows=[]
    for grp,t in both.groupby('cohort'):
        for method in sorted(set(t.method)-{'path_only'}):
            rows.append(dict(cohort=grp,**compare(t,'path_only',method)))
    pd.DataFrame(rows).to_csv(d/'additional_control_contrasts.csv',index=False)
    sens=pd.concat([pd.read_csv(p) for p in sorted((d/'product').glob('*_folds.csv'))])
    sens=sens[sens.method=='path_only'].groupby(['area','day','budget','buffer_m'],as_index=False)[cols].mean()
    sens.to_csv(d/'budget_buffer_dates.csv',index=False)
    full=sens[(sens.budget==32)&(sens.buffer_m==600)][['area','day','nirv_mae']].rename(columns={'nirv_mae':'reference_32_600'})
    sens=sens.merge(full,on=['area','day']);sens['difference']=sens.nirv_mae-sens.reference_32_600
    # Cells that lose quadrants at a higher donor budget require common-fold contrasts.
    f=pd.concat([pd.read_csv(p) for p in sorted((d/'product').glob('*_folds.csv'))]);f=f[f.method=='path_only']
    key=['area','day','quadrant'];base=f[(f.budget==32)&(f.buffer_m==600)][key+['nirv_mae']].rename(columns={'nirv_mae':'original'})
    common=f.merge(base,on=key,validate='many_to_one');common['gain_vs_32_600']=common.original-common.nirv_mae
    stats=common.groupby(['budget','buffer_m','area','day'],as_index=False).agg(gain=('gain_vs_32_600','mean'),nq=('quadrant','count'))
    stats.to_csv(d/'budget_buffer_paired.csv',index=False)
    opt=pd.read_csv(D/'PHYSICAL_FIELDS.csv');w=opt[opt.stratum=='all'].pivot(index=['cohort','field'],columns='method',values='median_mae');vals=[]
    for (cohort,field),row in w.iterrows():
        for method in w.columns:
            gain=1-row.ratio/row[method]
            vals.append(dict(cohort=cohort,field=field,control=method,relative_gain=gain,exceeds_2pct=gain>.02,exceeds_5pct=gain>.05,exceeds_10pct=gain>.1))
    pd.DataFrame(vals).to_csv(d/'physical_thresholds.csv',index=False)
    register=pd.read_csv(D/'RECRUITMENT.csv').query("final_state=='scored'")[['area','day','cohort']].rename(columns={'cohort':'recruitment'})
    eligible=recorded[recorded.cohort=='frozen_external'].merge(register,on=['area','day'],validate='many_to_one')
    group=eligible.groupby(['recruitment','area','method'],as_index=False).agg(dates=('day','size'),nirv_mae=('nirv_mae','mean'),nirv_rmse=('nirv_rmse','mean'))
    group.to_csv(D/'RECRUITMENT_COHORT_RESULTS.csv',index=False)
if __name__=='__main__':main()
