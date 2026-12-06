"""Use actual NASA acquisition polygons, in addition to tile names, to screen study centres."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from pathlib import Path
import json

import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point,Polygon
from alternative import D,AREAS,dump
from access import F,peek

CENTERS={'central_sands':(-89.51,44.25),'great_hungarian_plain':(20.54,47.25)}
def covers(polys,xy):
    if not polys:return None
    return any(Polygon(np.array(v.split(),float).reshape(-1,2)[:,::-1]).covers(Point(*xy)) for group in polys for v in group)
def main():
    def get(url):
        r=requests.get(url,timeout=70);r.raise_for_status();return r.json()['feed']['entry']
    queries=json.loads((F/'candidate_source.json').read_bytes())['queries']
    cand=pd.read_csv(D/'candidates.csv'); ids=set(cand.L30)|set(cand.S30)
    with ThreadPoolExecutor(max_workers=4) as pool: entries=[e for doc in pool.map(get,queries) for e in doc if e['title'] in ids]
    lookup={x['title']:{'id':x['id'],'polygon':x.get('polygons',[]),'start':x['time_start'],'cloud':x.get('cloud_cover'),'https_link':('https://cmr.earthdata.nasa.gov/search/concepts/'+x['id']+'.umm_json')} for x in entries}
    assert ids==set(lookup)
    dump(D/'original_footprints.json',lookup)
    alt=pd.read_csv(D/'alternative/intake.csv')
    a_lookup={x['id']:x for x in json.loads((D/'alternative/catalogue.json').read_bytes())}
    src=pd.read_csv(D/'source_access.csv').set_index('scene')
    masks={r['scene']:r for r in json.loads((D/'partial_mask_results.json').read_bytes())}
    sheets=[]
    for name,frame,levels in [('requested_2018_2019',cand,lookup),('equivalent_dates',alt,a_lookup)]:
        for row in frame.to_dict('records'):
            area=row['area'];l,s=row['L30'],row['S30']
            gl,gs=(covers(levels[k]['polygon'],CENTERS[area]) for k in (l,s))
            if name=='requested_2018_2019':
                assets=bool(src.loc[l,'mirror_tiff'] and src.loc[s,'mirror_tiff'])
                status='awaiting_authorized_HLS' if not assets else 'paired_source_available'
            else:
                assets=row['both_masks'];status='awaiting_authorized_HLS' if not assets else 'paired_source_available'
                pp=D/'alternative/states'/(area+'_'+row['day']+'.json')
                if pp.exists():status=json.loads(pp.read_bytes())['stage']
            if gl is False or gs is False:status='centre_outside_source_footprint'
            if l in masks and not masks[l]['necessary_receiver_count_possible']:status='no_clear_Landsat_receiver'
            if name=='equivalent_dates' and row['prior_status'] not in ('new','outside_intake'):status='historical_record'
            sheets.append(dict(row,cohort=name,l_covers=gl,s_covers=gs,paired_public_mask=assets,status=status))
    data=pd.DataFrame(sheets);data.to_csv(D/'field_eligibility.csv',index=False)
    print(data.groupby(['cohort','area','status']).size().to_string(),flush=True)
    # Probe the official catalogue and exact C2 PAN from a later acquisition.
    checks={}
    url='https://landsatlook.usgs.gov/stac-server/search'
    r=requests.get(url,params={'collections':'landsat-c2l1','bbox':'-89.54,44.22,-89.48,44.28','datetime':'2023-07-01T00:00:00Z/2023-07-31T23:59:59Z','limit':50},timeout=38)
    r.raise_for_status()
    items=[it for it in r.json()['features'] if it['id'].startswith('LC08_L1TP') and it['id'].endswith('T1')]
    if items:
        obj=items[0]; pan=next((a for a in obj['assets'].values() if '_B8.TIF' in a.get('href','').upper()),None)
        if pan:
            href=pan['href'];checks['L1_pan']={'url':href,**peek(href)}
            if '/data/' in href:
                public='https://usgs-landsat.s3.us-west-2.amazonaws.com/'+href.split('/data/')[1]
                checks['usgs_aws_unsigned']={'url':public,**peek(public)}
        checks['official_id']=obj['id']
        parts=obj['id'].split('_');pr=parts[2];day=parts[3]
        for col in ('01','02'):
            pref=f'LC08/{col}/{pr[:3]}/{pr[3:]}/LC08_L1TP_{pr}_{day}_'
            res=requests.get('https://storage.googleapis.com/storage/v1/b/gcp-public-data-landsat/o',params={'prefix':pref,'delimiter':'/','fields':'prefixes,nextPageToken','maxResults':10},timeout=20)
            checks['google_'+col]=dict(http=res.status_code,exact_prefix=pref,matches=res.json().get('prefixes',[]))
    checks['ms_L1']=requests.get('https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l1',timeout=20).json()['summaries']['platform']
    dump(D/'later_native_pan_sources.json',checks);print(checks,flush=True)
if __name__=='__main__':main()
