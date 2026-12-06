"""Save actual Fmask windows for all retrievable historical granules."""
import io
import json
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window
import requests
from access import D

def main():
    rows=pd.read_csv(D/'source_access.csv')
    token=requests.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/hls2euwest/hls2',timeout=25)
    token.raise_for_status(); sas=token.json()['token']
    out=D/'available_masks';out.mkdir(exist_ok=True);result=[]
    locations={'T34TDT':(20.54,47.25),'T15TYK':(-89.51,44.25)}
    for r in rows[rows.mirror_tiff].itertuples():
        dest=out/(r.scene+'.Fmask.tif')
        response=requests.get(r.mirror_url+'?'+sas,timeout=(10,50))
        if response.status_code!=200: raise RuntimeError(f'Incomplete source read for {r.scene}: HTTP {response.status_code}')
        raw=response.content
        with rasterio.MemoryFile(raw) as memory, memory.open() as src:
            coord=locations[r.scene.split('.')[2]]
            x,y=Transformer.from_crs(4326,src.crs,always_xy=True).transform(*coord)
            row,col=src.index(x,y);window=Window(col-80,row-80,160,160)
            data=src.read(1,window=window);assert data.shape==(160,160)
            with rasterio.open(dest,'w',driver='GTiff',dtype=data.dtype,count=1,width=160,height=160,crs=src.crs,
                               transform=src.window_transform(window),nodata=src.nodata,compress='deflate') as dst: dst.write(data,1)
        clean=((data&63)==0)&((data>>6)<=2)
        n=[int(clean[i:i+80,j:j+80].sum()) for i in (0,80) for j in (0,80)]
        result.append(dict(scene=r.scene,url=r.mirror_url,source_bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest(),
                           local_window=dest.name,window_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                           row_offset=row-80,col_offset=col-80,clear_pixels=int(clean.sum()),quadrant_clear_counts=n,
                           necessary_receiver_count_possible=max(n)>=100))
    (D/'partial_mask_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print([(r['scene'],r['quadrant_clear_counts']) for r in result])
if __name__=='__main__':main()
