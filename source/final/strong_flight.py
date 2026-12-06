"""Compare real airborne narrow-NIR footprint integrals at 16 fixed receiving phases."""
import sys,json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from affine import Affine
from rasterio.enums import Resampling
from preregister import F,ROOT,WORK
sys.path.insert(0,str(ROOT/'scripts'))
import hls_v6_airborne_response_score as optical
from hls_v6_joint_sampling import conserved_sharpen

out=F/'strong/optics'
out.mkdir(exist_ok=True)
def parent_mean(a):
    h,w=a.shape
    return a.reshape(h//2,2,w//2,2).mean(axis=(1,3))
def lift(a):return a.repeat(2,axis=0).repeat(2,axis=1)
def local_slope(x,y):
    # Unweighted least squares on a 3x3 parent neighborhood. Only coarse
    # observations enter the slope. Unit detail gain is the fixed fallback.
    valid=np.isfinite(x+y)
    def total(a):return uniform_filter(np.where(valid,a,0.),size=3,mode='nearest')
    n=total(np.ones_like(x)); denom=n*total(x*x)-total(x)**2
    return np.divide(n*total(x*y)-total(x)*total(y),denom,out=np.ones_like(x),where=(denom>1e-12)&(n>=4/9))
def run_field(rec,cohort):
    band,grid=optical.load_airborne(rec);tf,crs=grid[1:];side=int(min(grid[0])*tf.a//20)
    coarse=((side,side),Affine(20,0,tf.c,0,-20,tf.f),crs)
    fine=((2*side,2*side),coarse[1]*Affine.scale(.5),crs)
    narrow=optical.area_at(band['Sentinel-2B:B8A'],grid,coarse)
    wide=optical.area_at(band['Sentinel-2B:B08'],grid,fine)
    red=optical.area_at(band['Sentinel-2B:B04'],grid,coarse)
    wide20=parent_mean(wide); good=(narrow>.03)&(wide20>.03)
    detail=wide-lift(wide20)
    ratio,check=conserved_sharpen(wide,fine,narrow,coarse)
    sfim=lift(narrow)*np.divide(wide,lift(wide20),out=np.full_like(wide,np.nan),where=lift(good))
    highpass=np.where(lift(good),lift(narrow)+detail,np.nan)
    regression=np.where(lift(good),lift(narrow)+lift(local_slope(wide20,narrow))*detail,np.nan)
    full=lift(good)&np.isfinite(ratio+sfim)
    np.testing.assert_allclose(sfim[full],ratio[full],atol=1e-7,rtol=0)
    checks={}
    for k,a in [('ratio',ratio),('parent_SFIM',sfim),('additive_HP',highpass),('local_regression',regression)]:
        p=parent_mean(a);v=good&np.isfinite(p);checks[k]=float(np.max(np.abs(p[v]-narrow[v])))
        assert checks[k]<=1e-6
    base=dict(cohort=cohort,field=rec['identifier'],lat=rec['centre_longitude_latitude'][1],lon=rec['centre_longitude_latitude'][0])
    info=[];summ=[]
    veg20=np.divide(wide20-red,wide20+red,out=np.full_like(red,np.nan),where=(wide20+red)>0)
    for dy,dx in product(optical.PHASES,repeat=2):
        n=int((side*20-max(dx,dy))//30);dest=((n,n),Affine(30,0,tf.c+dx,0,-30,tf.f-dy),crs)
        ref=optical.area_at(band['Sentinel-2B:B8A'],grid,dest)
        estim={'coarse_area':optical.area_at(narrow,coarse,dest)}
        for name,a in [('ratio',ratio),('parent_SFIM',sfim),('additive_HP',highpass),('local_regression',regression)]:
            estim[name]=optical.area_at(a,fine,dest)
        for name,k in [('bilinear',Resampling.bilinear),('cubic',Resampling.cubic)]:
            estim[name]=optical.remap(narrow,coarse[1],crs,*dest,k)
        mask=np.logical_and.reduce([np.isfinite(ref),*[np.isfinite(v) for v in estim.values()]])
        if not mask.any():
            info.append(base|dict(dx=dx,dy=dy,common_pixels=0));continue
        np.testing.assert_allclose(estim['parent_SFIM'][mask],estim['ratio'][mask],atol=1e-7,rtol=0)
        texture=optical.area_at(abs(detail),fine,dest)
        vegetation=optical.area_at(veg20,coarse,dest)
        ys,xs=np.indices((n,n))
        # Exact fraction of each receiver covered by partially sampled 20 m parents.
        def contained_length(origin):return 20*(np.floor((origin+30)/20)-np.ceil(origin/20))
        cut=1-contained_length(dx+xs*30)*contained_length(dy+ys*30)/900
        strata={'all':mask,'partial fraction 5/9':cut<.7,'partial fraction 1':cut>=.7}
        for variable,data in [('B08 texture',texture),('MSI NDVI',vegetation)]:
            v=mask&np.isfinite(data)
            if v.any():
                low,high=np.quantile(data[v],[1/3,2/3]);strata.update({variable+' low':v&(data<=low),variable+' mid':v&(data>low)&(data<=high),variable+' high':v&(data>high)})
        for label,keep in strata.items():
            keep=mask&keep
            if not keep.any():continue
            for method,value in estim.items():
                e=value[keep]-ref[keep]
                summ.append(base|dict(dx=dx,dy=dy,stratum=label,method=method,n=int(keep.sum()),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e*e)))))
        info.append(base|dict(dx=dx,dy=dy,common_pixels=int(mask.sum())))
    pd.DataFrame(summ).to_csv(out/(rec['identifier']+'_phases.csv'),index=False)
    (out/(rec['identifier']+'_checks.json')).write_text(json.dumps(dict(source=rec['url'],centroid=rec['centre_longitude_latitude'],native_shape=grid[0],native_resolution=tf.a,checks=checks,phases=info),indent=2))
    print(rec['identifier'],len(info),len(summ),flush=True)
def main(which):
    if which=='development':
        d=WORK/'new/airborne'
        paths=[d/json.loads(p.read_bytes())['receipt'] for p in d.glob('*_results.json')]
    else:
        assert (F/'strong/SELECTION_LOCK.json').exists()
        d=F/'strong/registered_flights'
        paths=[d[r['receipt']] for p in d.glob('*_intake.json') if (r:=json.loads(p.read_bytes()))['status']=='accepted']
    for p in sorted(paths):
        rec=json.loads(p.read_bytes());run_field(rec,which)
if __name__=='__main__':main(sys.argv[1])
