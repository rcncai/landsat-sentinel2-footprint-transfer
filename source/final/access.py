"""Audit catalogue and file accessibility, without opening evaluation reflectance."""
import csv
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests

F = Path(__file__).resolve().parent
D = F/'registry'
ROOT = F.parent
AZURE = 'https://hls2euwest.blob.core.windows.net/hls2'
TIFF = (b'II*\x00',b'MM\x00*',b'II+\x00',b'MM\x00+')

def azure_url(scene):
    _,sensor,tile,instant,_,_ = scene.split('.')
    date = datetime.strptime(instant,'%Y%jT%H%M%S')
    return f'{AZURE}/{sensor}/{tile[1:3]}/{tile[3]}/{tile[4:]}/{date:%Y/%m/%d}/{scene}/{scene}.Fmask.tif'

def peek(url, params=None):
    try:
        with requests.get(url,params=params,headers={'Range':'bytes=0-15'},allow_redirects=False,stream=True,timeout=(8,20)) as r:
            loc=urlsplit(r.headers.get('Location','')).hostname or ''
            verified=r.status_code in (200,206) and next(r.iter_content(4),b'') in TIFF
            return {'status':r.status_code,'redirect_host':loc,'tiff':verified}
    except requests.RequestException as e:
        return {'status':type(e).__name__,'redirect_host':'','tiff':False}

def main():
    assert (D/'PROTOCOL_FREEZE.json').is_file()
    candidates=list(csv.DictReader((D/'candidates.csv').open()))
    ids={r[k] for r in candidates for k in ('L30','S30')}
    query=json.loads((F/'candidate_source.json').read_bytes())
    assets={}
    for url in query['queries']:
        resp=requests.get(url,timeout=75); resp.raise_for_status()
        for entry in resp.json()['feed']['entry']:
            scene=entry['title']
            if scene not in ids: continue
            links=[a['href'] for a in entry['links'] if a.get('href','').startswith('https://') and '/lp-prod-protected/' in a.get('href','') and a['href'].lower().endswith('.tif')]
            assets[scene]=sorted(set(links))
    if ids!=set(assets) or not all(assets.values()):raise ValueError(f'CMR only resolved {len(assets)} of {len(ids)} exact granules')
    (D/'cmr_source_assets.json').write_text(json.dumps(assets,indent=2),encoding='utf-8')
    token=requests.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/hls2euwest/hls2',timeout=25)
    token.raise_for_status(); token=token.json()['token']
    catalogue=json.loads((ROOT/'JAG_Work/sources/stac_jag_2020_central_sands.json').read_bytes())
    ctrl=catalogue['records'][0]; assert azure_url(ctrl['id'])==ctrl['assets']['Fmask']['href']
    good=peek(azure_url(ctrl['id'])+'?'+token)
    print('Public mirror 2020 positive control:',good,flush=True)
    def check(scene):
        nasa=next(u for u in assets[scene] if u.endswith('.Fmask.tif'))
        a=peek(nasa); b=peek(azure_url(scene)+'?'+token)
        return dict(scene=scene,nasa_url=nasa,mirror_url=azure_url(scene),**{'nasa_'+k:v for k,v in a.items()},**{'mirror_'+k:v for k,v in b.items()})
    with ThreadPoolExecutor(max_workers=7) as pool: rows=list(pool.map(check,sorted(ids)))
    with (D/'source_access.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    home=Path.home()
    checks=[home/'.netrc',home/'_netrc',home/'.urs_cookies',home/'.earthdata_cookies',home/'.config/earthengine/credentials',home/'.config/gcloud/application_default_credentials.json',Path(os.environ.get('APPDATA',str(home)))/'gcloud/application_default_credentials.json']
    cred_vars=['EARTHDATA_TOKEN','EARTHDATA_USERNAME','EARTHDATA_PASSWORD','EARTHDATA_USER','EDL_TOKEN','NETRC','GOOGLE_APPLICATION_CREDENTIALS']
    info={'utc':datetime.now(timezone.utc).isoformat(),'positive_control':{'id':ctrl['id'],**good},'responses':{k:dict(Counter(str(r[k]) for r in rows)) for k in ('nasa_status','nasa_redirect_host','mirror_status','mirror_tiff','nasa_tiff')},'local_auth_configuration_present':any(p.is_file() for p in checks) or any(bool(os.getenv(v)) for v in cred_vars)}
    (D/'source_access_summary.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(info)
if __name__=='__main__':main()
