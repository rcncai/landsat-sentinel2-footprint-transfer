"""Apply the original spatial, acquisition-time, and production rules to the independent public intake."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import requests
from shapely.geometry import Point,shape
from preregister import F,ROOT,WORK,sha

sys.path.insert(0,str(WORK/'code'))
import external_satellite as ext
from score_external import run as score
from hls_v6_inputs import available_pairs

D=F/'registry/alternative'
ATLAS=D/'stac'; ATLAS.mkdir(exist_ok=True)
ST= D/'states'; ST.mkdir(exist_ok=True)
def dump(p,d):p.write_text(json.dumps(d,indent=2,default=str),encoding='utf-8')
def item(scene,old):
    name=ATLAS/(scene+'.json')
    if name.is_file():return json.loads(name.read_bytes())
    if scene in old:doc=old[scene]
    else:
        kind='hls2-'+scene.split('.')[1].lower()
        u=f'https://planetarycomputer.microsoft.com/api/stac/v1/collections/{kind}/items/{scene}'
        r=requests.get(u,timeout=40)
        if r.status_code==404:return None
        r.raise_for_status();doc=r.json()
    assert doc['id']==scene
    dump(name,doc);return doc

def main():
    assert json.loads((D/'CANDIDATES_LOCK.json').read_bytes())['candidates_sha256']==sha(D/'candidates.csv')
    df=pd.read_csv(D/'intake.csv')
    df=df[df.prior_status.isin(['outside_intake','new']) & df.both_masks]
    old={r['id']:r for p in (WORK/'sources').glob('stac_jag*') if any(s in p.name for s in ('sands','hungarian')) for r in json.loads(p.read_bytes())['records']}
    ids=sorted(set(df.L30)|set(df.S30))
    with ThreadPoolExecutor(max_workers=6) as pool:
        atlas=dict(zip(ids,pool.map(lambda s:item(s,old),ids),strict=True))
    viable=[]
    for r in df.itertuples():
        a,s=atlas[r.L30],atlas[r.S30];center=ext.SITES[r.area]
        audit={'area':r.area,'day':r.day,'l30':r.L30,'s30':r.S30}
        if not(a and s):
            audit['stage']='missing_mirror_STAC';dump(ST/(r.area+'_'+r.day+'.json'),audit);continue
        audit['l_covers_center']=shape(a['geometry']).covers(Point(*center))
        audit['s_covers_center']=shape(s['geometry']).covers(Point(*center))
        audit['mirror_clock_minutes']=abs((pd.Timestamp(a['properties']['datetime'])-pd.Timestamp(s['properties']['datetime'])).total_seconds()/60)
        pairs=available_pairs({'records':[a,s]},r.area,location=center)
        if not pairs or a['properties']['platform']!='landsat-8':
            audit['stage']='original_catalogue_rule_failed'
            dump(ST/(r.area+'_'+r.day+'.json'),audit);continue
        rank,p=pairs[r.day]
        row={'area':r.area,'day':r.day,'landsat':r.L30,'sentinel':r.S30,'landsat_platform':a['properties']['platform'],'sentinel_platform':s['properties']['platform'],'center_lon_lat':center,'rank':list(rank),'nominated_gap_minutes':p[1]}
        viable.append((row,audit))
    print('Public catalogue passes:',[(r['area'],r['day']) for r,_ in viable],flush=True)
    if not viable:return
    token=ext.credentials([(r['day'],0,atlas[r['landsat']],atlas[r['sentinel']]) for r,_ in viable])
    def process(pair):
        r,audit=pair;name=r['area']+'_'+r['day'];receipt=ST/(name+'.json')
        try:
            q=ext.qualify(r,atlas,token);dump(ext.path(r,'qualify'),r|q)
            audit['qualification']=q['stage']
            if q['stage']=='source_qualified':
                o=ext.optical(r,atlas,token,q);dump(ext.path(r,'optical'),r|o);audit['stage']=o['stage'];audit['detail']=o.get('detail','')
                if o['stage']=='geometry_ready':
                    score(ROOT/o['case']); outcome=json.loads((ext.BASE/'scored'/(name+'.json')).read_bytes());audit['stage']=outcome['state']
            else:audit['stage']=q['stage'];audit['detail']=str(q.get('detail',''))[:1250]
        except Exception as exc:
            audit['stage']='qualification_or_source_error';audit['detail']=ext.note(exc);audit['error_type']=type(exc).__name__
        dump(receipt,audit);print(name,audit['stage'],flush=True)
    # Prediction capture uses process-wide instrumentation. Serialize actual score issuance.
    for candidate in viable:process(candidate)
if __name__=='__main__':main()
