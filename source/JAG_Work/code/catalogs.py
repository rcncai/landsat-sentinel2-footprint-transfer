from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import requests
from bs4 import BeautifulSoup
from pyproj import Transformer

from freeze import AIR, LOCK, SITES
from recover import ROOT, WORK, OLD, digest

OUT=WORK/'sources'
OUT.mkdir(exist_ok=True)
REMOTE='https://data.neonscience.org/api/v0/'


def get(url, **kwargs):
    for attempt in range(3):
        try:
            r=requests.get(url,timeout=(10,55),**kwargs); r.raise_for_status(); return r
        except requests.RequestException:
            if attempt==2: raise
            time.sleep(1+attempt)


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def provenance():
    z=get('https://zenodo.org/api/records/24713339').json()
    dump(OUT/'zenodo_record.json',z)
    for entry in z['files']:
        f=OUT/entry['key']; r=get(entry['links'].get('content') or entry['links']['self']); f.write_bytes(r.content)
        md5=hashlib.md5(r.content).hexdigest(); assert 'md5:'+md5==entry['checksum']
        print('Zenodo',entry['key'],len(r.content),entry['checksum'],digest(f), 'local match',digest(f)==digest(OLD/'Reproducibility_for_Review.zip'),flush=True)
    repo=get('https://api.github.com/repos/shuangchencc/SSHM/git/trees/main',params={'recursive':'1'}).json()
    dump(OUT/'sshm_repository.json',repo)
    print('SSHM tree', [p['path'] for p in repo['tree']][:20],flush=True)


def literature():
    bib=(WORK/'baseline/tex/references.bib').read_text(encoding='utf-8'); doi=set(re.findall(r'(?im)^\s*doi\s*=\s*\{([^}]+)',bib))
    doi.update(['10.1016/j.jag.2025.104571','10.1016/j.jag.2025.105004','10.1016/j.jag.2026.105219','10.1016/j.rse.2026.115384','10.1016/j.rse.2025.115084'])
    def one(d):
        for base in ('https://api.crossref.org/works/','https://api.datacite.org/dois/'):
            try:
                r=requests.get(base+d,timeout=25)
                if r.ok:
                    j=r.json(); return {'doi':d,'registry':base,'metadata':j.get('message',j.get('data'))}
            except requests.RequestException: pass
        return {'doi':d,'registry':'unverified'}
    with ThreadPoolExecutor(8) as pool: dump(OUT/'reference_registry.json',list(pool.map(one,sorted(doi))))
    pages={'journal_guide':'https://www.sciencedirect.com/journal/international-journal-of-applied-earth-observation-and-geoinformation/publish/guide-for-authors','elsevier_ai':'https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals'}
    for k,url in pages.items():
        r=requests.get(url,timeout=25); soup=BeautifulSoup(r.text,'html.parser'); (OUT/(k+'.txt')).write_text(soup.get_text('\n',strip=True),encoding='utf-8'); print(k,r.status_code,len(r.text),flush=True)


def airborne():
    p=get(REMOTE+'products/DP3.30006.002').json()['data']; rows={v['siteCode']:v for v in p['siteCodes']}
    for name in AIR:
        site=get(REMOTE+'sites/'+name).json()['data']; months=sorted(v for v in rows[name]['availableMonths'] if '2022'<=v[:4]<='2024'); month=months[-1]
        url=REMOTE+'data/DP3.30006.002/'+name+'/'+month
        try:
            report=get(url).json()['data']; files=[v for v in report['files'] if v['name'].endswith('.h5') and 'reflectance' in v['name'].lower()]
        except requests.HTTPError:
            bucket='neon-aop-provisional-products'; api=f'https://storage.googleapis.com/storage/v1/b/{bucket}/o'; year=month[:4]
            prefix=f"{year}/FullSite/{site['domainCode']}/{year}_{name}_"
            folders=get(api,params={'prefix':prefix,'delimiter':'/','fields':'prefixes'}).json().get('prefixes',[])
            files=[]
            for folder in sorted(folders):
                listing=get(api,params={'prefix':folder+'L3/Spectrometer/Reflectance/','maxResults':1000,'fields':'nextPageToken,items(name,md5Hash,size,generation)'}).json()
                assert not listing.get('nextPageToken')
                files.extend({'name':x['name'].split('/')[-1],'url':f"https://storage.googleapis.com/{bucket}/{x['name']}",'size':int(x['size']),'md5base64':x['md5Hash'],'generation':x['generation']} for x in listing.get('items',[]) if x['name'].endswith('bidirectional_reflectance.h5'))
        lon,lat=site['siteLongitude'],site['siteLatitude']; zone=int((lon+180)//6+1); x,y=Transformer.from_crs(4326,32600+zone,always_xy=True).transform(lon,lat)
        def distance(f):
            m=re.search(r'_(\d{6})_(\d{7})_',f['name']); return (int(m[1])+500-x)**2+(int(m[2])+500-y)**2
        ranked=sorted(files,key=lambda f:(distance(f),f['name']))
        dump(OUT/(name+'_air_catalog.json'),{'site':name,'month':month,'site_coordinates':[lon,lat],'source':url,'files':ranked}); print(name,month,len(ranked),ranked[0]['name'] if ranked else '',flush=True)


def satellite(supplement=False):
    from extension import EXTRA,SUP
    sites=EXTRA if supplement else SITES
    sys.path.insert(0,str(ROOT/'scripts')); import hls_v6_inputs as h
    h.R6=OUT
    def collect(spec):
        area,year=spec; center=sites[area]
        cat=h.get_catalogue(area,region=(center,(f'{year}-01-01',f'{year}-12-31')),branch=f'jag_{year}')
        return area,[{'day':p[0],'nominated_gap_minutes':p[1],'landsat':p[2]['id'],'sentinel':p[3]['id'],'landsat_platform':'landsat-8','sentinel_platform':p[3]['properties']['platform'],'rank':list(rank),'area':area,'center_lon_lat':center} for rank,p in h.available_pairs(cat,area,location=center).values() if p[2]['properties']['platform']=='landsat-8']
    rows={area:[] for area in sites}
    with ThreadPoolExecutor(6) as pool:
        for name,pairs in pool.map(collect,[(a,y) for a in sites for y in ((2018,2019,2020,2021) if supplement else (2019,2020,2021))]): rows[name].extend(pairs)
    selected={area:sorted(pairs,key=lambda p:p['rank'])[:15 if supplement else 12] for area,pairs in rows.items()}
    dump(OUT/('additional_pairs.json' if supplement else 'pair_selection.json'),{'freeze_sha256':digest(SUP if supplement else LOCK),'all_candidates':rows,'selected':selected}); print({k:(len(v),len(selected[k])) for k,v in rows.items()},flush=True)


if __name__=='__main__':
    assert LOCK.exists()
    {'provenance':provenance,'satellite':satellite,'additional':lambda:satellite(True),'airborne':airborne,'literature':literature}[sys.argv[1]]()
