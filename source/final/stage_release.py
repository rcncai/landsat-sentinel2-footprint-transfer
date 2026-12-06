"""Reproduce the reported 17+11 programme from the previously frozen pixel predictions."""
import argparse
import json
import tempfile
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
from inference import compare
from factorial import scores, NAMES
from preregister import F, WORK
from summarize import MEASURES

SCORED = WORK / 'new/external_satellite/scored'
ADDITIONAL = F / 'strong/product'
OUTPUT = F / 'stage_results'


def save(frame, path):
    frame.to_csv(path, index=False, lineterminator='\n', float_format='%.16g')


def compute(destination):
    destination.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(WORK / 'new/analysis/external_date_scores.csv')
    early = set(zip(previous.area, previous.day))
    assert len(early) == 17
    frozen = json.loads((F / 'strong/SELECTION_LOCK.json').read_bytes())
    assert frozen['method'] == 'path_only'
    epochs = defaultdict(list)
    rows = []
    for path in sorted(SCORED.glob('*.npz')):
        case = json.loads(path.with_suffix('.json').read_bytes())
        area, day = case['area'], case['day']
        assert case['state'] == 'scored'
        earlier = (area, day) in early
        stage = 'earlier' if earlier else 'time_holdout'
        chosen = 'B' if earlier else frozen['method']
        endpoint = analysis.endpoint(path, allow_optional_fallback=True)
        with np.load(path) as base, np.load(ADDITIONAL / path.name) as component:
            for key in ('rows','cols'):
                np.testing.assert_array_equal(base[key], component[key])
            methods = base['method'].tolist()
            selected = component['prediction'][:, component['method'].tolist().index(chosen), :]
            if earlier:
                np.testing.assert_allclose(selected,base['prediction'][:,methods.index('B'),:],atol=1e-12,rtol=0)
            masked = {key for key,code in NAMES.items() if code in case['fallbacks']}
            issued = {key:base['prediction'][:,k,:] for k,key in enumerate(methods) if key not in masked}
            issued['selected'] = selected
            quad = 2*(base['rows'] >= 80) + (base['cols'] >= 80).astype(int)
            truth = base['target']
            for method,prediction in issued.items():
                for q in np.unique(quad):
                    keep=quad==q
                    rows.append(dict(stage=stage,area=area,day=day,quadrant=int(q),method=method,
                        configuration=chosen if method=='selected' else method,
                        pixels=int(keep.sum()),**scores(prediction[keep],truth[keep])))
            names=['L30','HLS','A']
            ix=[endpoint['method'].index(name) for name in names]
            endpoint['val']=np.concatenate((endpoint['val'][:,ix,:],analysis.indices(selected)[:,None,2:]),axis=1)
            endpoint['method']=[*names,'selected']
            endpoint['configuration']=chosen
            epochs[area].append(endpoint)
    fold=pd.DataFrame(rows)
    date=fold.groupby(['stage','area','day','method','configuration'],as_index=False)[MEASURES].mean()
    chosen_dates=date[date.method=='selected']
    assert chosen_dates.groupby('stage').size().to_dict()=={'earlier':17,'time_holdout':11}
    assert chosen_dates[chosen_dates.stage=='time_holdout'].groupby('area').size().to_dict()=={'central_sands':4,'great_hungarian_plain':7}
    check=pd.read_csv(F/'release_tables/FINAL_DATE_RESULTS.csv')
    for r in chosen_dates.itertuples():
        expected=check[(check.area==r.area)&(check.day==r.day)&(check.method==r.configuration)]
        assert len(expected)==1
        np.testing.assert_allclose([getattr(r,k) for k in MEASURES],expected[MEASURES].iloc[0],atol=2e-12,rtol=0)
    save(fold,destination/'fold_scores.csv')
    save(date,destination/'date_scores.csv')
    save(date.groupby(['area','method'],as_index=False).agg(dates=('day','size'),**{k:(k,'mean') for k in MEASURES}),destination/'region_scores.csv')
    traces=[]
    for group,frame in [('combined',date),*date.groupby('stage')]:
        for control in ['HLS','A','G15','G1','G2','R']:
            traces.append(dict(stage=group,**compare(frame,'selected',control)))
    save(pd.DataFrame(traces),destination/'paired_contrasts.csv')
    temporal=[]
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        previous_out=analysis.OUT
        analysis.OUT=Path(scratch)
        try:
            for site,visits in sorted(epochs.items()):
                visits.sort(key=lambda d:d['day'])
                shared=visits[0]['keys']
                for v in visits[1:]:shared=np.intersect1d(shared,v['keys'])
                for n,(left,right) in enumerate(pairwise(visits)):
                    for scope,support in [('adjacent',None),('all_site_dates',shared)]:
                        _,est=analysis.interval(left,right,support,scope,n)
                        temporal.extend(dict(**row,first_configuration=left['configuration'],last_configuration=right['configuration']) for row in est)
        finally:
            analysis.OUT=previous_out
    intervals=pd.DataFrame(temporal)
    assert len(intervals.query("scope=='adjacent' and method=='selected' and index=='NIRv'"))==23
    save(intervals,destination/'two_endpoint_scores.csv')
    t=analysis.cluster(intervals)
    save(t[t.method=='selected'],destination/'two_endpoint_contrasts.csv')
    return pd.DataFrame(traces)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUTPUT)
    args=parser.parse_args()
    result=compute(args.out)
    print(result[result.control.isin(['A','HLS'])][['stage','control','test_date','control_date','date_percent','win_dates','win_regions']].to_string(index=False))
