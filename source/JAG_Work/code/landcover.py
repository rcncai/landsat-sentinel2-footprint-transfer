"""Crop the open ESA WorldCover 2021 map and assign the majority 10 m class on each receiver."""
import math
import sys
from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.windows import from_bounds,Window
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds
from recover import ROOT,WORK,digest

EXT=WORK/'new/external_satellite'; STORE=WORK/'new/landcover'; STORE.mkdir(exist_ok=True)


def crop(area,rec):
    path=STORE/(area+'.tif'); meta=STORE/(area+'.json')
    if path.exists() and meta.exists(): return
    ref=next(row for row in rec['layers'] if (row['side'],row['band'])==('s','B04'))
    with rasterio.open(ROOT/ref['path']) as f:
        box=transform_bounds(f.crs,4326,*f.bounds,densify_pts=21)
    lon=math.floor((box[0]+box[2])/6)*3;lat=math.floor((box[1]+box[3])/6)*3; key=f"{'N' if lat>=0 else 'S'}{abs(lat):02d}{'E' if lon>=0 else 'W'}{abs(lon):03d}"
    url=f'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{key}_Map.tif'
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='35',GDAL_HTTP_MAX_RETRY='3'):
        with rasterio.open(url) as src:
            win=from_bounds(*box,src.transform); x0,y0=math.floor(win.col_off)-3,math.floor(win.row_off)-3; win=Window(x0,y0,math.ceil(win.width)+7,math.ceil(win.height)+7); assert x0>=0 and y0>=0 and x0+win.width<=src.width and y0+win.height<=src.height
            values=src.read(1,window=win); profile={'driver':'GTiff','crs':src.crs,'transform':src.window_transform(win),'width':values.shape[1],'height':values.shape[0],'count':1,'dtype':str(values.dtype),'nodata':0,'compress':'deflate'}
    with rasterio.open(path,'w',**profile) as out:out.write(values,1)
    meta.write_text(json.dumps({'site':area,'product':'ESA WorldCover 2021 v200','source':url,'sha256':digest(path),'window':[x0,y0,win.width,win.height]},indent=2),encoding='utf-8'); print(area,key,flush=True)


if __name__=='__main__':
    records=json.loads((ROOT/'results/hls_v6/landsat8_c1_external/HLS_NATIVE_INPUTS.json').read_bytes())['dates']
    records.extend(json.loads(p.read_bytes())['case'] for p in (EXT/'cases').glob('*.json'))
    for area,rec in {r['area']:r for r in records if r.get('status')=='ok'}.items(): crop(area,rec)
