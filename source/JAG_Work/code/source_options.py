import concurrent.futures as cf
import requests
from catalogs import REMOTE, OUT, dump

def lookup(ent):
    k,u=ent
    try:
        r=requests.get(u,timeout=20,stream=True); data=next(r.iter_content(90000),b''); print(k,r.status_code,r.url.split('?')[0],r.headers.get('Content-Type'),repr(data[:165]),flush=True)
        if k in ('rec','site') and r.ok:
            j=requests.get(u,timeout=20).json()['data']; print(k,next((v for v in j['siteCodes'] if v['siteCode']=='BART'),{}) if k=='rec' else [j.get(x) for x in ('siteLatitude','siteLongitude','domainCode')],flush=True)
        if k=='guidepdf' and data[:4]==b'%PDF': (OUT/'guide.pdf').write_bytes(requests.get(u,timeout=40).content)
        if k.startswith('gfa') and 'There was a problem' not in data.decode(errors='ignore') and r.status_code==200:
            from bs4 import BeautifulSoup
            (OUT/(k+'.txt')).write_text(BeautifulSoup(requests.get(u,timeout=35).content,'html.parser').get_text('\n',strip=True),encoding='utf-8')
    except Exception as e: print(k,type(e).__name__,flush=True)

if __name__=='__main__':
    base=REMOTE+'data/DP3.30006.002/BART/2024-08'
    cases={'rec':REMOTE+'products/DP3.30006.002','site':REMOTE+'sites/BART','basic':base+'?package=basic','expanded':base+'?package=expanded','release':base+'?release=RELEASE-2026','prov':base+'?release=PROVISIONAL','alt':base.replace('data.neonscience','api.neonscience'),'simple':base,'tileindex':'https://storage.googleapis.com/neon-aop-provisional-products/2024/FullSite/D01/2024_BART_6/Metadata/','guidepdf':'https://legacyfileshare.elsevier.com/gfa/jag.pdf','gfaalt':'https://www.elsevier.com/journals/international-journal-of-applied-earth-observation-and-geoinformation/1569-8432/guide-for-authors','gfasd':'https://www.sciencedirect.com/journal/international-journal-of-applied-earth-observation-and-geoinformation/publish/guide-for-authors?via=ihub'}
    with cf.ThreadPoolExecutor(10) as ex: list(ex.map(lookup,cases.items()))
