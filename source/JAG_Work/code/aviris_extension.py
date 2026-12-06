from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys
from urllib.parse import urljoin
from unittest.mock import patch

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from catalogs import get, dump
from recover import ROOT, WORK, digest
from extension import SUP

sys.path.insert(0,str(ROOT/'scripts'))
import hls_v6_airborne_response_windows as win
import hls_v6_airborne_response_score as score

DEST=WORK/'new'/'airborne'; DEST.mkdir(exist_ok=True)
CAT=DEST/'FLIGHT_SELECTION.json'; ORIGIN=win.source.NASA_ROOT


def select():
    listing=get(ORIGIN); links=BeautifulSoup(listing.text,'html.parser').select('a[href]')
    found={}
    for a in links:
        href=a['href']; key=re.search(r'(ang(2023\d{4})t\d{6}_\d+_L2A[^/?]+_RFL_ORT\.nc)$',href,re.I)
        if key: found.setdefault(key[2],set()).add(urljoin(ORIGIN,href))
    used={'20231022','20231109','20231115'}
    for p in (ROOT/'results/hls_v6/airborne_response_witness').glob('*spectral_window_receipt.json'):
        for day in re.findall(r'ang(2023\d{4})t',p.read_text(encoding='utf-8')): used.add(day)
    days=sorted(set(found)-used); assert len(days)>=4,(list(found),ORIGIN)
    selected={}
    for i in np.linspace(0,len(days)-1,4).round().astype(int):
        d=days[i]; links=sorted(found[d]); mid=len(links)//2; selected[d]=[links[j] for j in sorted(range(len(links)),key=lambda j:(abs(j-mid),j))]
    data={'protocol':digest(SUP),'catalogue':ORIGIN,'historical_exclusions':sorted(used),'all_dates_and_files':{k:sorted(v) for k,v in found.items()},'selected':selected}
    if CAT.exists(): assert json.loads(CAT.read_bytes())==data
    else: dump(CAT,data)
    print('Selected flight dates',list(selected),flush=True)


def field(record):
    band,grid=score.load_airborne(record); data=score.headroom(band,grid,'Landsat-9:B5'); tf=grid[1]; from affine import Affine
    side=int((min(grid[0])*tf.a)//20); top=Affine(10.,0.,tf.c,0.,-10.,tf.f); dest=((side*2,side*2),top,grid[2]); wi,na=[score.area_at(band[k],grid,dest) for k in ('Sentinel-2B:B08','Sentinel-2B:B8A')]
    def cells(a): return a.reshape(side,2,side,2).transpose(0,2,1,3).reshape(-1,4)
    w,n=cells(wi),cells(na); valid=np.isfinite(w+n).all(axis=1)&(w.mean(axis=1)>.03)&(n.mean(axis=1)>.03); w,n=w[valid],n[valid]; wa=(w/w.mean(axis=1,keepdims=True)-1).ravel(); na=(n/n.mean(axis=1,keepdims=True)-1).ravel()
    data['within_parent']={'n_complete':len(n),'correlation':float(np.corrcoef(wa,na)[0,1]),'relative_anomaly_rmse':float(np.sqrt(np.mean((na-wa)**2)))}
    return data


def measure(entry):
    day,urls=entry; failures=[]; out=DEST/f'{day}_results.json'
    if out.exists(): return
    for j,url in enumerate(urls):
        ident=f'jag_{day}_{j:02}'; receipt=DEST/f'{ident}_spectral_window_receipt.json'
        try:
            if receipt.exists(): record=json.loads(receipt.read_bytes())
            else:
                with win.source.remote(url,1000000) as stream: etag,size=stream.etag,stream.size
                record=win.sample({'identifier':ident,'kind':'aviris','url':url,'source_etag':etag,'source_bytes':size,'documentation':'https://doi.org/10.3334/ORNLDAAC/2419'})
            res=field(record); dump(out,{'day':day,'source':url,'receipt':receipt.name,'failures':failures,'results':res,'freeze_sha256':digest(CAT)})
            print(day,'accepted',url.rsplit('/',1)[-1],flush=True); return
        except Exception as e:
            failures.append({'source':url,'type':type(e).__name__,'reason':str(e)[:200]});dump(DEST/f'{day}_attempts.json',failures); print(day,'source attempt',j,str(e)[:105],flush=True)


if __name__=='__main__':
    select()
    if len(sys.argv)>1 and sys.argv[1]=='run':
        with patch.multiple(win.source, DATA=DEST,OUT=DEST):
            with ThreadPoolExecutor(4) as ex: list(ex.map(measure,json.loads(CAT.read_bytes())['selected'].items()))
