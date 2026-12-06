"""Paired region/date inference, exposure accounting and pre-outcome candidate lock."""
from datetime import datetime,timezone
import json,sys
import numpy as np
import pandas as pd
from preregister import F,ROOT,WORK,sha
from strong_product import STORE,OUT
from factorial import NAMES
from summarize import MEASURES
D=F/'strong'
def load():
    old=pd.read_csv(WORK/'new/analysis/external_date_scores.csv')
    frozen=set(zip(old.area,old.day))
    tables=[]
    for p in sorted(STORE.glob('*_folds.csv')):
        rows=pd.read_csv(p); rows=rows[(rows.budget==32)&(rows.buffer_m==600)]
        a,d=rows.iloc[0][['area','day']];state=json.loads((OUT/(p.name.removesuffix('_folds.csv')+'.json')).read_bytes())
        source=pd.DataFrame(state['folds'])
        source=source[~source.method.isin(rows.method)]
        source=source[~source.method.isin([k for k,v in NAMES.items() if v in state['fallbacks']])]
        f=pd.concat([source,rows]);f['cohort']='development' if (a,d) in frozen else 'frozen_external'
        f.loc[f.method=='no_donor_fit','budget']=0;tables.append(f)
    return pd.concat(tables)
def compare(frame,proposed,comp):
    wide=frame.pivot(index=['area','day'],columns='method',values='nirv_mae')[[proposed,comp]].dropna()
    diff=wide[comp]-wide[proposed];grp=diff.groupby(level='area');g=[s.to_numpy() for _,s in grp]
    if not g:return {}
    rng=np.random.default_rng(96081);N=25000
    labels=rng.integers(len(g),size=(len(g),N));distinct=np.zeros(N);date=np.zeros(N)
    for v in g:date+=rng.choice(v,(N,len(v)),replace=True).sum(axis=1)/len(diff)
    for slot in labels:
        for k,v in enumerate(g):
            at=slot==k;distinct[at]+=rng.choice(v,(sum(at),len(v))).mean(axis=1)/len(g)
    adj=comp in (['G1','G2','path_only'] if proposed=='B' else ['G1','G2','B'])
    alpha=.05/(3 if adj else 1)
    lo,hi=np.quantile(distinct,[alpha/2,1-alpha/2])
    site=grp.mean();s=wide.groupby(level='area').mean()
    d=dict(tested=proposed,control=comp,regions=len(g),dates=len(wide),win_dates=int((diff>0).sum()),win_regions=int((site>0).sum()),date_gain=diff.mean(),date_lo=np.quantile(date,.025),date_hi=np.quantile(date,.975),gain=site.mean(),lo=lo,hi=hi,simultaneous=adj,
           test_date=wide[proposed].mean(),control_date=wide[comp].mean(),test_site=s[proposed].mean(),control_site=s[comp].mean(),worst_region=site.idxmin(),worst_region_gain=site.min(),worst_date_gain=diff.min(),date_percent=100*diff.mean()/wide[comp].mean(),site_percent=100*site.mean()/s[comp].mean())
    for v in (.0001,.0002,.0005):
        d[f'criterion_{v:g}']='superior' if lo>v and (site>0).all() else 'inferior' if hi< -v and (site<0).all() else 'equivalent' if -v<lo and hi<v else 'inconclusive'
    return d
def summary():
    df=load()
    daily=df.groupby(['cohort','area','day','method'],as_index=False)[MEASURES].mean()
    daily.to_csv(D/'date_scores.csv',index=False)
    d=daily.groupby(['cohort','area','method'],as_index=False)[MEASURES].mean()
    d.to_csv(D/'region_scores.csv',index=False)
    allset=daily.copy();allset['cohort']='combined'
    traces=[];leave=[]
    for cohort,frame in pd.concat([daily,allset]).groupby('cohort'):
        for prop in ('B','path_only'):
            for comp in sorted(set(frame.method)-{prop}):
                x=compare(frame,prop,comp)
                if x:traces.append(dict(cohort=cohort,**x))
        for area in sorted(set(frame.area)):
            g=frame[frame.area!=area].groupby(['area','method']).nirv_mae.mean().groupby('method').mean()
            for k in g.index:leave.append(dict(cohort=cohort,held_out=area,method=k,remaining_equal_region_mae=g[k],gain_vs_A=g['A']-g[k]))
    pd.DataFrame(leave).to_csv(D/'leave_region_out.csv',index=False)
    tab=pd.DataFrame(traces);tab.to_csv(D/'paired_inference.csv',index=False)
    opt=pd.concat([pd.read_csv(p) for p in sorted((D/'optics').glob('*_phases.csv'))])
    optical=opt.groupby(['cohort','field','stratum','method'],as_index=False).agg(phases=('mae','count'),median_mae=('mae','median'),median_rmse=('rmse','median'))
    optical.to_csv(D/'optical_field_medians.csv',index=False)
    return tab,optical
def freeze():
    tab,opt=summary()
    g=tab[(tab.cohort=='development')&(tab.tested=='B')]
    r=g[g.control=='path_only'].iloc[0]
    assert int(r.dates)==17
    choose='B' if r.lo>.0002 and r.win_regions==r.regions else 'path_only'
    simple=tab[(tab.tested==choose)&(tab.cohort=='development')&tab.control.isin(['native_only','companion_only','no_B08_detail'])]
    print(simple[['control','gain','lo','hi','criterion_0.0002']].to_string(index=False))
    o=opt[(opt.cohort=='development')&(opt.stratum=='all')].pivot(index='field',columns='method',values='median_mae')
    assert len(o)==4
    print(o.to_string());print('ratio increment',r.gain,r.lo,r.hi)
    native=simple[simple.control=='native_only'].iloc[0]
    if native['criterion_0.0002']=='equivalent':choose='native_only'
    # A coarse-only method could meet the physical criterion only by
    # reproducing the footprint integral within the separately frozen margin.
    if any(simple[simple.control.isin(['companion_only','no_B08_detail'])]['criterion_0.0002']=='equivalent') and ((o.coarse_area-o.ratio).abs()/o.coarse_area<.05).all():
        raise RuntimeError('A further eligible coarse-only simplification requires comparison')
    rd=dict(method=choose,registered_protocol=sha(D/'STRONG_PROTOCOL_FREEZE.json'),ratio_difference=dict(estimate=r.gain,lower=r.lo,upper=r.hi),simple_alternatives=simple[['control','gain','lo','hi','criterion_0.0002']].to_dict('records'),
        optics_medians=o.to_dict('index'),basis='All 17 previously exposed dates and four measured historical flight fields. No new product or independent physical score has been inspected. Parent-matched SFIM is a computationally interchangeable implementation of the conservative optical ratio on complete aligned parents.',
        region_inference='Sites with an equal vote, 25000 paired hierarchical draws, 3 prespecified simultaneous comparisons. Margins in preliminary protocol.',
        code={p.relative_to(ROOT).as_posix():sha(p) for p in [F/'strong_product.py',F/'strong_flight.py',F/'inference.py',WORK/'code/factorial.py',WORK/'code/score_external.py',ROOT/'scripts/hls_v6_blend_area_footprint.py',ROOT/'scripts/hls_v6_joint_sampling.py',D/'blind_satellite_dates.csv']})
    p=D/'SELECTION_LOCK.json'
    if p.exists():
        old=json.loads(p.read_bytes());old.pop('utc');assert old==rd
    else:p.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**rd),indent=2))
    print('Selected',choose,sha(p))
if __name__=='__main__':freeze() if sys.argv[1]=='freeze' else summary()
