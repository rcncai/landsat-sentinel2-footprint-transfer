"""Revisit temporarily inaccessible higher-priority flight lines and retain all screened lines."""
import json
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from aviris_extension import win,DEST,field,CAT,dump,digest
from catalogs import get


def one(entry):
    day,j,url=entry; ident=f'jag_{day}_{j:02}'; out=DEST/(ident+'_recovery.json')
    if out.exists() and 'results' in json.loads(out.read_bytes()): return
    for attempt in range(3):
        try:
            with win.source.remote(url,1000000) as stream: etag,size=stream.etag,stream.size
            rec=win.sample({'identifier':ident,'kind':'aviris','url':url,'source_etag':etag,'source_bytes':size,'documentation':'https://doi.org/10.3334/ORNLDAAC/2419'})
            dump(out,{'day':day,'source':url,'receipt':ident+'_spectral_window_receipt.json','rank_zero_based':j,'results':field(rec),'freeze_sha256':digest(CAT)}); print(ident,'recovered',flush=True);return
        except Exception as e: dump(out,{'day':day,'source':url,'rank_zero_based':j,'reason':str(e)[:160]});print(ident,type(e).__name__,flush=True)


if __name__=='__main__':
    jobs=[]
    for p in sorted(DEST.glob('*_results.json')):
        r=json.loads(p.read_bytes()); jobs.extend((r['day'],j,s['source']) for j,s in enumerate(r['failures']) if s['type'] in ('ConnectionError','SSLError','ReadTimeout','Timeout'))
    with patch.multiple(win.source,DATA=DEST,OUT=DEST):
        with ThreadPoolExecutor(2) as ex: list(ex.map(one,jobs))
