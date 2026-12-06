"""Catalogue-only supplemental register and exact public-HLS provider probes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import json
from urllib.parse import urlencode

import pandas as pd
import requests
from access import D,ROOT,peek,azure_url
from preregister import sha,idtime,AREAS,grid_key

CMR='https://cmr.earthdata.nasa.gov/search/granules.json'
PERIODS=((2016,2017),(2020,2021))
def dump(path,doc):
    path.write_text(json.dumps(doc,indent=2,ensure_ascii=False),encoding='utf-8')
def catalogue(tile,span,product):
    sensor='L30' if product=='HLSL30' else 'S30'
    q={'short_name':product,'version':'2.0','temporal':f'{span[0]}-01-01T00:00:00Z,{span[1]}-12-31T23:59:59Z','granule_ur':f'HLS.{sensor}.{tile}.*','options[granule_ur][pattern]':'true','page_size':2000}
    u=CMR+'?'+urlencode(q)
    r=requests.get(u,timeout=90);r.raise_for_status()
    entries=r.json()['feed']['entry']
    assert len(entries)<2000
    return [{'id':x['title'],'day':idtime(x['title']).date().isoformat(),'start':x['time_start'],'cloud':float(x.get('cloud_cover',100)),
             'cmr_id':x['id'],'polygon':x.get('polygons',[]),'sensor':sensor,'query':u} for x in entries]

def main():
    save=D/'alternative';save.mkdir(exist_ok=True)
    policy=save/'PLAN.json'
    if not policy.exists():dump(policy,{
        'registered_utc':datetime.now(timezone.utc).isoformat(),'reason':'Additional author-authorized equivalent observations; no new held-out scores examined before registration.',
        'period':'2016–2017 and 2020–2021, the other full years of joint Sentinel-2 / Landsat observations in the matching Collection 1 PAN era. Same sites, exact original tile, HLS v2.0 and production algorithm. Limit a separate later-year diagnostic to actual public native C2 PAN availability.',
        'sampling':'All catalogue candidates in both sites. Two clocks <=45 min, cloud <=65%, choose minimum cloud sum, maximum clock gap then stable IDs within day. Exclude all previously evaluated dates. Retain metadata-only/outside-intake dates as separately identified. No changes to accuracy or geometry rules. Recompute base 17 separately for comparability. The additional cohort must not replace or double-count any original candidate.',
        'original_protocol_sha256':sha(D/'PROTOCOL_FREEZE.json'),'source_script_sha256':sha(Path(__file__))})
    assert json.loads(policy.read_bytes())['source_script_sha256']==sha(Path(__file__))
    old=pd.read_csv(ROOT/'JAG_Work/new/analysis/recruitment.csv')
    known=pd.read_csv(D/'candidates.csv')
    cached=save/'catalogue.json'
    if not cached.exists():
        specs=[(t,p,prod) for t in AREAS for p in PERIODS for prod in ('HLSL30','HLSS30')]
        with ThreadPoolExecutor(max_workers=4) as pool: records=[r for batch in pool.map(lambda s:catalogue(*s),specs) for r in batch]
        dump(cached,records)
    records=json.loads(cached.read_bytes()); rows=[]
    for tile,area in AREAS.items():
        g=pd.DataFrame([r for r in records if r['id'].split('.')[2]==tile and r['cloud']<=65])
        for day,batch in g.groupby('day'):
            pairs=[]
            for l in batch[batch.sensor=='L30'].itertuples():
                for s in batch[batch.sensor=='S30'].itertuples():
                    g1=abs((idtime(l.id)-idtime(s.id)).total_seconds()/60);g2=abs((pd.Timestamp(l.start)-pd.Timestamp(s.start)).total_seconds()/60)
                    if max(g1,g2)<=45:pairs.append((l.cloud+s.cloud,max(g1,g2),l.id,s.id,g1,g2,l.cmr_id,s.cmr_id))
            if not pairs:continue
            opt=min(pairs); hist=old[(old.area==area)&(old.day==day)]
            status='new' if hist.empty else hist.iloc[0].final_state
            assert not ((known.area==area)&(known.day==day)).any()
            rows.append(dict(area=area,day=day,cloud_sum=opt[0],max_gap_min=opt[1],L30=opt[2],S30=opt[3],id_gap_min=opt[4],catalogue_gap_min=opt[5],l_cmr=opt[6],s_cmr=opt[7],prior_status=status))
    df=pd.DataFrame(rows).sort_values(['area','cloud_sum','max_gap_min','L30','S30']);df['rank']=df.groupby('area').cumcount()+1
    df.to_csv(save/'candidates.csv',index=False)
    cand=df[df.prior_status.isin(('new','outside_intake'))]
    ids=sorted(set(cand.L30)|set(cand.S30))
    print('Additional candidates',len(cand),'of',len(df),'registered before asset access',flush=True)
    plan2=save/'CANDIDATES_LOCK.json'
    if not plan2.exists():dump(plan2,dict(utc=datetime.now(timezone.utc).isoformat(),candidates_sha256=sha(save/'candidates.csv'),catalogue_sha256=sha(cached)))
    assert json.loads(plan2.read_bytes())['candidates_sha256']==sha(save/'candidates.csv')
    tok=requests.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/hls2euwest/hls2',timeout=30);tok.raise_for_status();token=tok.json()['token']
    def probe(s):
        u=azure_url(s); x=peek(u+'?'+token);return dict(scene=s,url=u,**x)
    with ThreadPoolExecutor(max_workers=8) as pool: probed=list(pool.map(probe,ids))
    pd.DataFrame(probed).to_csv(save/'access.csv',index=False)
    yes={r['scene'] for r in probed if r['tiff']};df['both_masks']=df.L30.isin(yes)&df.S30.isin(yes)
    df.to_csv(save/'intake.csv',index=False)
    print(df[df.both_masks].groupby('area').size().to_dict(),flush=True)
if __name__=='__main__':main()
