"""Generate journal-facing product, regional, temporal and physical tables from the locked outputs."""
import argparse
import json
from pathlib import Path
import pandas as pd
from preregister import F,WORK

def build(output):
    output.mkdir(parents=True,exist_ok=True)
    stage=F/'stage_results'
    published=F/'release_tables'
    historical=WORK/'baseline/repro/tables'
    dates=pd.read_csv(stage/'date_scores.csv')
    old=pd.read_csv(historical/'same_day_all_scores.csv')
    lookup=json.loads((WORK/'baseline_stats/REPLAY.json').read_bytes())['methods']
    rows=[]
    for grp,size,src,methods in [('Original',12,old,[lookup[k] for k in ('HLS','A','B')]),
                                ('Earlier',17,dates[dates.stage=='earlier'],['HLS','A','selected']),
                                ('Holdout',11,dates[dates.stage=='time_holdout'],['HLS','A','selected'])]:
        for vi in ('ndvi','nirv'):
            means=src.groupby('method')[vi+'_mae'].mean()
            assert src[['area','day']].drop_duplicates().shape[0]==size
            rows.append([grp,size,vi.upper() if vi=='ndvi' else 'NIRv',*[means[k] for k in methods]])
    def render(df,name):df.to_csv(output/(name+'.csv'),index=False,float_format='%.16g',lineterminator='\n')
    render(pd.DataFrame(rows,columns=['Panel','Dates','Index','HLS','A','Selected transfer']),'Table_1')
    red=pd.read_csv(stage/'region_scores.csv'); red=red[red.method.isin(['HLS','A','selected'])]
    render(red,'regional_product')
    t=pd.read_csv(stage/'two_endpoint_scores.csv')
    render(t[t.scope=='adjacent'].groupby(['area','index','method'],as_index=False).agg(intervals=('mae','size'),mae=('mae','mean'),rmse=('rmse','mean'),min_days=('days','min'),max_days=('days','max')),'regional_temporal')
    p=pd.read_csv(published/'PHYSICAL_FIELDS.csv').query("cohort=='frozen_external' and stratum=='all'")
    render(p,'airborne_reconstruction')
    k=pd.read_csv(F/'strong/receiver_kernels/receiver_contrasts.csv').query("cohort=='frozen_external' and stratum=='all'")
    render(k,'airborne_receiving_kernels')
    for src,name in [('FINAL_RESULTS','time_holdout_controls'),('RECRUITMENT_COHORT_RESULTS','recruitment_cohorts'),('JOINT_ENDPOINT_CHALLENGE','joint_endpoint_comparisons')]:
        a=pd.read_csv(published/(src+'.csv'))
        if src=='FINAL_RESULTS':a=a.query("cohort=='frozen_external' and tested=='path_only'")
        render(a,name)
    render(pd.read_csv(stage/'paired_contrasts.csv'),'selected_product_contrasts')
    render(pd.read_csv(stage/'two_endpoint_contrasts.csv'),'selected_change_contrasts')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=F/'paper_tables')
    build(p.parse_args().out)
