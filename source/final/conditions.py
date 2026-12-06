"""Assign predictor-side conditions to paired receivers; summarize at date and region level."""
from collections import defaultdict
import json,sys
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from pyproj import Transformer
from scipy.ndimage import maximum_filter,minimum_filter
from preregister import F,ROOT,WORK
from strong_product import OUT,STORE,BASE
from strata import classes
from factorial import bands
D=F/'strong'
def strata(p):
    rec=json.loads((BASE/'cases'/(p.stem+'.json')).read_bytes())
    c=rec['case'];area,day=c['area'],c['day']
    with np.load(p) as z,np.load(STORE/p.name) as extra:
        r,x=z['rows'],z['cols'];m=z['method'].tolist();assert np.array_equal(r,extra['rows']) and np.array_equal(x,extra['cols'])
        pred={k:z['prediction'][:,i] for i,k in enumerate(m)}
        pred.update({str(k):extra['prediction'][:,i] for i,k in enumerate(extra['method'])})
        target=bands(z['target']);aff=Affine(*z['transform']);crs=z['crs'].item()
    def source(side,b):
        layer=next(v for v in c['layers'] if (v['side'],v['band'])==(side,b))
        with rasterio.open(ROOT/layer['path']) as f:
            assert aff.almost_equals(f.transform);im=f.read(1)
            return im,f.nodata
    parts=2*(r>=80)+(x>=80)
    zen=abs(source('s','VZA')[0][r,x].astype(float)-source('l','VZA')[0][r,x])*.01
    strict=(np.maximum(source('s','Fmask')[0][r,x]>>6,source('l','Fmask')[0][r,x]>>6)<=1)&(zen<2.)
    raw,nd=source('s','B8A');valid=raw!=nd
    high=maximum_filter(np.where(valid,raw,-np.inf),3);low=minimum_filter(np.where(valid,raw,np.inf),3)
    texture=(high-low)[r,x];q1,q2=np.quantile(texture,[1/3,2/3])
    yr=pd.Timestamp(day);seas=['DJF','MAM','JJA','SON'][(yr.month%12)//3]
    north=c['center_lon_lat'][1]>=0
    season=dict(zip(['DJF','MAM','JJA','SON'],['winter','spring','summer','autumn'] if north else ['summer','autumn','winter','spring']))[seas]
    common=np.ones(len(r),bool)
    groups=[('year',str(yr.year),common),('season',season,common),('platform',c['sentinel_platform'],common),('view','0 to <2 deg',zen<2),('view','2 to <4 deg',(zen>=2)&(zen<4)),('view','4 to 6 deg',zen>=4),('QC','low aerosol and view difference <2 deg',strict),('B8A 3x3 range','low',texture<=q1),('B8A 3x3 range','middle',(texture>q1)&(texture<=q2)),('B8A 3x3 range','high',texture>q2)]
    xx,yy=aff*(x+.5,r+.5)
    with rasterio.open(WORK/'new/landcover'/(area+'.tif')) as land:
        h=land.read(1);inv=~land.transform;tr=Transformer.from_crs(crs,land.crs,always_xy=True);labs=[]
        for dy in (-10,0,10):
            for dx in (-10,0,10):
                cx,cy=inv*tr.transform(xx+dx,yy+dy);cx=np.floor(cx).astype(int);cy=np.floor(cy).astype(int);ok=(cx>=0)&(cy>=0)&(cx<h.shape[1])&(cy<h.shape[0]);arr=np.zeros(len(r),int);arr[ok]=h[cy[ok],cx[ok]];labs.append(arr)
    cover=np.zeros(len(x),int)
    for k in classes:cover[(np.stack(labs)==k).sum(axis=0)>=5]=k
    groups += [('land_cover',name,cover==k) for k,name in {0:'Mixed or unclassified',**classes}.items()]
    results=[]
    for k in ['path_only','B','HLS','A','G1','G2','R','no_B08_detail','native_only','companion_only','G15']:
        err=bands(pred[k])-target
        for family,level,mask in groups:
            for q in np.unique(parts):
                use=mask&(parts==q)
                if use.sum()<20:continue
                results.append(dict(area=area,day=day,quadrant=int(q),family=family,level=level,method=k,n=int(use.sum()),nirv_mae=abs(err[use,3]).mean(),nirv_rmse=np.sqrt((err[use,3]**2).mean()),nir_mae=abs(err[use,1]).mean(),ndvi_mae=abs(err[use,2]).mean()))
    return results
def main():
    records=[r for p in sorted(OUT.glob('*.npz')) if (STORE/p.name).exists() for r in strata(p)]
    t=pd.DataFrame(records);t.to_csv(D/'conditions_folds.csv',index=False)
    days=t.groupby(['family','level','area','day','method'],as_index=False).agg(n=('n','sum'),nirv_mae=('nirv_mae','mean'),nirv_rmse=('nirv_rmse','mean'))
    days.to_csv(D/'conditions_dates.csv',index=False)
    rows=[]
    for (family,level),g in days.groupby(['family','level']):
        w=g.pivot(index=['area','day'],columns='method',values='nirv_mae')
        for k in sorted(set(w)-{'path_only'}):
            d=(w[k]-w.path_only).dropna();a=d.groupby(level='area').mean()
            rows.append(dict(family=family,level=level,control=k,days=len(d),regions=len(a),receivers=int(g[g.method=='path_only'].n.sum()),region_gain=a.mean(),date_gain=d.mean(),region_wins=int((a>0).sum()),date_wins=int((d>0).sum()),worst_region_gain=a.min()))
    for label in classes.values():
        if not any(i['family']=='land_cover' and i['level']==label for i in rows):rows.append(dict(family='land_cover',level=label,control='all',days=0,regions=0,receivers=0))
    pd.DataFrame(rows).to_csv(D/'conditions_overview.csv',index=False)
if __name__=='__main__':main()
