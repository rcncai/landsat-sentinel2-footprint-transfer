"""Ingest original LP DAAC GeoTIFF downloads through the user's authenticated browser."""
import csv
import html
import json
import sys
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from preregister import F,ROOT,WORK,sha
from geography import CENTERS
REG=F/'registry'; DATA=F/'nasa';DATA.mkdir(exist_ok=True); PORTAL=DATA/'browser';PORTAL.mkdir(exist_ok=True)
DOWN=Path.home()/'Downloads'; BASE=WORK/'new/external_satellite'
RAW=ROOT/'data/raw/lpdaac_hls_v2'
sys.path.insert(0,str(ROOT/'scripts'))
from hls_v5_products import LAYERS
from hls_v6_inputs import ADDITIONAL
from hls_v6_overlap_transfer import thin

def dump(p,x):p.write_text(json.dumps(x,indent=2,default=str),encoding='utf-8')
def nav():
    source=pd.read_csv(REG/'field_eligibility.csv')
    return source[source.status=='awaiting_authorized_HLS'].copy()
def catalog():
    orig=json.loads((REG/'cmr_source_assets.json').read_bytes())
    alt=DATA/'alternative_assets.json'
    return orig | (json.loads(alt.read_bytes()) if alt.exists() else {})
def original_url(scene,band):
    product='HLS'+scene.split('.')[1]+'.020'
    return f'https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/{product}/{scene}/{scene}.{band}.tif'
def pages(stage,urls):
    content=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Registered NASA HLS downloads</title><body><h1>Registered HLS '+stage+'</h1>']
    for u in sorted(set(urls)):
        assert u.startswith('https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/')
        content.append('<p><a href="'+html.escape(u,quote=True)+'">'+html.escape(u.rsplit('/',1)[1])+'</a></p>')
    (PORTAL/(stage+'.html')).write_text('\n'.join(content)+'</body></html>',encoding='utf-8')
    for i in range(0,len(content)-1,18):
        (PORTAL/f'{stage}_{i//18+1:02}.html').write_text('\n'.join([content[0],*content[i+1:i+19]])+'</body></html>',encoding='utf-8')
    # Standard top-level links keep Earthdata authentication inside the browser.
    # The browser controls popup and download permissions for each request.
    buttons=[]
    for i in range(0,len(content)-1,10):
        buttons.append('<section><button type="button" onclick="for (const a of this.parentElement.querySelectorAll(\'a\')) {window.open(a.href,\'_blank\',\'noopener\')}">Request NASA files '+str(i+1)+' to '+str(min(i+10,len(content)-1))+'</button>'+''.join(content[i+1:i+11])+'</section>')
    (PORTAL/(stage+'_groups.html')).write_text(content[0]+''.join(buttons)+'</body></html>',encoding='utf-8')
    print(stage,len(set(urls)),'registered source files requested')
def fullfile(scene,band):
    from preregister import idtime,AREAS
    parts=scene.split('.');name=scene+'.'+band+'.tif'
    stored=RAW/AREAS[parts[2]]/idtime(scene).date().isoformat()/parts[1]/name
    if stored.is_file():return stored
    p=DOWN/(scene+'.'+band+'.tif')
    if p.is_file():return p
    return None
def crop(row,side,band):
    scene=getattr(row,'L30' if side=='l' else 'S30'); path=fullfile(scene,band)
    if path is None:return None
    folder=BASE/('quality' if band in ['Fmask','VZA','SZA'] else 'hls'); folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'{row.area}_{row.day}_{side}_{band}.tif'
    receipt=DATA/'layers'/(scene+'.'+band+'.json');receipt.parent.mkdir(exist_ok=True)
    if dest.is_file() and receipt.exists():
        info=json.loads(receipt.read_bytes());assert info['sha256']==sha(dest);return info
    with rasterio.open(path) as src:
        assert src.shape==(3660,3660) and src.res==(30.,30.) and src.count==1
        tags=src.tags();xy=Transformer.from_crs(4326,src.crs,always_xy=True).transform(*CENTERS[row.area])
        r,c=src.index(*xy); win=Window(c-80,r-80,160,160); data=src.read(1,window=win)
        assert data.shape==(160,160) and src.width>=win.col_off+160 and src.height>=win.row_off+160
        with rasterio.open(dest,'w',driver='GTiff',dtype=data.dtype,count=1,width=160,height=160,crs=src.crs,transform=src.window_transform(win),nodata=src.nodata,compress='deflate') as dst:dst.write(data,1)
    info={'side':side,'band':band,'status':'ok','source':original_url(scene,band),'path':dest.relative_to(ROOT).as_posix(),'sha256':sha(dest),'bytes':dest.stat().st_size,'source_sha256':sha(path),'source_bytes':path.stat().st_size,'source_tags':tags,'offset':[r-80,c-80]}
    dump(receipt,info); return info
def obtain(stage):
    sources=catalog();needs=[];records=[]
    for row in nav().itertuples():
        prior=DATA/'mask_states'/(row.area+'_'+row.day+'.json')
        qr=BASE/'status'/f'{row.area}_{row.day}_qualify.json'
        if stage in ('angles','spectral') and (not prior.exists() or not json.loads(prior.read_bytes()).get('potential')): continue
        if stage=='spectral' and (not qr.exists() or json.loads(qr.read_bytes()).get('stage') not in ('source_qualified','awaiting_green','need_hls_spectral')):continue
        bands={'masks':{'l':['Fmask'],'s':['Fmask']},'angles':{'l':['VZA','SZA'],'s':['VZA','SZA']},'spectral':{k:[b for b in dict.fromkeys((*LAYERS[k],*ADDITIONAL[k])) if b not in ('VZA','SZA','Fmask')] for k in ('l','s')}}[stage]
        layers={}
        for side,scene in [('l',row.L30),('s',row.S30)]:
            for band in bands[side]:
                u=original_url(scene,band)
                if scene in sources:assert u in sources[scene]
                r=crop(row,side,band)
                if r is None:needs.append(u)
                else:layers[side,band]=r
        if stage=='masks' and len(layers)==2:
            arr=[]
            for side in ('l','s'):
                with rasterio.open(ROOT/layers[side,'Fmask']['path']) as src:
                    arr.append(src.read(1))
                    if side=='l':frame=src.transform
                    else:assert frame==src.transform
            valid=np.logical_and.reduce([((a&63)==0)&((a>>6)<=2) for a in arr])
            rr,cc=np.indices(valid.shape);q=2*(rr>=80)+(cc>=80).astype(int);bounds=[]
            for n in range(4):
                mask=q==n;donors=valid&(distance_transform_edt(~mask,sampling=30)>=600)
                bounds.append([int((valid&mask).sum()),len(thin(donors,8)[0]) if donors.any() else 0])
            note={'area':row.area,'day':row.day,'cohort':row.cohort,'clear_pixels':int(valid.sum()),'upper_bounds_per_quadrant':bounds,'potential':any(x>=100 and y>=32 for x,y in bounds)}
            prior.parent.mkdir(exist_ok=True);dump(prior,note);records.append(note)
    pages(stage,needs)
    if records:print('Full mask pairs',len(records),'potential',sum(x['potential'] for x in records))
if __name__=='__main__':obtain(sys.argv[1])
