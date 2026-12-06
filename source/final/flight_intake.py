"""Acquire the preregistered flight windows without calculating prediction errors."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from unittest.mock import patch
from preregister import F, ROOT, WORK
sys.path.insert(0,str(WORK/'code'))
from aviris_extension import win

DEST=F/'strong/registered_flights'
DEST.mkdir(exist_ok=True)
def acquire(entry):
    ident,kind,urls=entry
    failures=[]
    summary=DEST/(ident+'_intake.json')
    if summary.exists() and json.loads(summary.read_bytes()).get('status')=='accepted':return
    for index,url in enumerate(urls):
        name=f'{ident}_{index:02d}'
        try:
            with win.source.remote(url,1000000) as remote:
                etag,size=remote.etag,remote.size
            rec=win.sample(dict(identifier=name,kind=kind,url=url,source_etag=etag,source_bytes=size,documentation='https://doi.org/10.3334/ORNLDAAC/2419' if kind=='aviris' else 'https://data.neonscience.org/data-products/DP3.30006.002'))
            summary.write_text(json.dumps(dict(status='accepted',source=url,receipt=name+'_spectral_window_receipt.json',failures=failures),indent=2))
            print(ident,'accepted',rec['cube_shape'],flush=True);return
        except Exception as e:
            failures.append(dict(url=url,detail=str(e).split('?')[0][:400],exception=type(e).__name__))
            summary.write_text(json.dumps(dict(status='source_attempt_failed',failures=failures),indent=2))
            print(ident,index,failures[-1]['detail'],flush=True)
def main():
    receipt=next((WORK/'new/airborne').glob('*spectral_window_receipt.json'))
    from preregister import sha
    for p,digest in json.loads(receipt.read_bytes())['source_laboratory_response_sha256'].items():
        assert sha(ROOT/p)==digest
    lock=json.loads((F/'strong/STRONG_PROTOCOL_FREEZE.json').read_bytes())
    days=lock['validation_sources']['JPL AVIRIS-NG BioSCape']['days_and_ranked_urls']
    items=[]
    for d,urls in days.items():
        middle=len(urls)//2
        items.append(('bioscape_'+d,'aviris',[urls[i] for i in sorted(range(len(urls)),key=lambda k:(abs(k-middle),k))]))
    for yr,domain,site,flight,tile in [('2022','D05','LIRO','3','290000_5097000'),('2023','D03','DSNY','7','454000_3113000')]:
        leaf=f'{yr}/FullSite/{domain}/{yr}_{site}_{flight}/L3/Spectrometer/Reflectance/NEON_{domain}_{site}_DP3_{tile}_bidirectional_reflectance.h5'
        items.append((site+'_'+yr,'neon',[f'https://storage.googleapis.com/{b}/'+leaf for b in ('neon-aop-provisional-products','neon-aop-products')]))
    with patch.multiple(win.source,DATA=DEST,OUT=DEST),ThreadPoolExecutor(4) as pool:list(pool.map(acquire,items))
if __name__=='__main__':main()
