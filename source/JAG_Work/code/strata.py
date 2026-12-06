"""Descriptive external sensitivity by measured viewing angle, mapped cover, platform and spatial block."""
import json
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from pyproj import Transformer
from recover import ROOT,WORK
from factorial import bands

BASE=WORK/'new/external_satellite'; OUT=WORK/'new/analysis'
classes={10:'Tree cover',20:'Shrubland',30:'Grassland',40:'Cropland',50:'Built-up',60:'Sparse vegetation',70:'Snow and ice',80:'Water',90:'Wetland',95:'Mangroves',100:'Moss and lichen'}
def analyze():
    records=[]; blocks=[]
    for f in sorted((BASE/'scored').glob('*.npz')):
        case=json.loads((BASE/'cases'/(f.stem+'.json')).read_bytes()); scene=case['case']; area=scene['area']
        with np.load(f) as z, rasterio.open(WORK/'new/landcover'/(area+'.tif')) as cover:
            rows,cols=z['rows'],z['cols']; affine=Affine(*z['transform']); x,y=affine*(cols+.5,rows+.5); conv=Transformer.from_crs(str(z['crs'].item()),cover.crs,always_xy=True); inv=~cover.transform; labels=[]; im=cover.read(1)
            for dy in (-10,0,10):
                for dx in (-10,0,10):
                    c,r=inv*conv.transform(x+dx,y+dy); c,r=np.floor(c).astype(int),np.floor(r).astype(int); inside=(r>=0)&(c>=0)&(r<im.shape[0])&(c<im.shape[1]); sampled=np.zeros(len(r),int); sampled[inside]=im[r[inside],c[inside]]; labels.append(sampled)
            cover_id=np.zeros(len(rows),int)
            for cls in classes: cover_id[(np.stack(labels)==cls).sum(axis=0)>=5]=cls
            zen={}
            for layer in case['ancillary']['layers']:
                if layer['band']=='VZA':
                    with rasterio.open(ROOT/layer['path']) as s:
                        assert s.transform.almost_equals(affine); zen[layer['side']]=s.read(1)[rows,cols].astype(float)*.01
            gap=np.abs(zen['s']-zen['l']); assert np.max(gap)<=6.00001
            quadrant=2*(rows>=80)+(cols>=80); block=8*(rows//20)+cols//20; obs=bands(z['target'])
            groups=[('land_cover',v,cover_id==k) for k,v in classes.items()]+[('land_cover','Mixed or unclassified',cover_id==0),('platform',scene['sentinel_platform'],np.ones(len(rows),bool))]
            groups += [('view_difference',tag,cond) for tag,cond in [('0 to <2 deg',gap<2),('2 to <4 deg',(gap>=2)&(gap<4)),('4 to 6 deg',gap>=4)]]
            for mi,m in enumerate(z['method']):
                err=np.abs(bands(z['prediction'][:,mi,:])-obs)
                for kind,label,valid in groups:
                    for q in np.unique(quadrant):
                        sel=valid&(quadrant==q)
                        if sel.sum()>=30: records.append([area,scene['day'],q,kind,label,str(m),int(sel.sum()),*err[sel].mean(axis=0)])
                for b in np.unique(block):
                    sel=block==b
                    if sel.sum()>=30: blocks.append([area,scene['day'],int(b),str(m),int(sel.sum()),*err[sel].mean(axis=0)])
    fields=['red_mae','nir_mae','ndvi_mae','nirv_mae']
    df=pd.DataFrame(records,columns=['area','day','quadrant','stratum','level','method','pixels',*fields]); df.to_csv(OUT/'strata_folds.csv',index=False)
    group=['stratum','level','method']; daily=df.groupby([*group,'area','day'],as_index=False)[fields].mean(); daily.groupby(group,as_index=False).agg(dates=('day','count'),regions=('area','nunique'),**{c:(c,'mean') for c in fields}).to_csv(OUT/'strata_overview.csv',index=False)
    df=pd.DataFrame(blocks,columns=['area','day','block_600m','method','pixels',*fields]);df.to_csv(OUT/'block_scores.csv',index=False)
    daily=df.groupby(['area','day','method'],as_index=False)[fields].mean()
    from summarize import paired
    pd.DataFrame([paired(daily,m,c) for m in fields for c in ['HLS','A','G1','G2']]).to_csv(OUT/'equal_block_contrasts.csv',index=False)
if __name__=='__main__': analyze()
