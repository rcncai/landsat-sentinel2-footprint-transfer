"""Cross native reconstruction with receiver interpolation on measured airborne fields."""
import json,sys
from datetime import datetime,timezone
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from affine import Affine
from rasterio.enums import Resampling
from preregister import F,WORK,ROOT,sha
from strong_flight import optical,parent_mean,lift,conserved_sharpen,local_slope
S=F/'strong/receiver_kernels'
def protocol():
    S.mkdir(exist_ok=True)
    p=S/'SUBSTITUTION_SCOPE.json'
    if p.exists():return
    p.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),role='Exploratory follow-up specified after all primary results. Same frozen eight fields and 16 phases. No further selection or optimization.',kernel=['area','bilinear','cubic'],reconstruction=['coarse','ratio','parent_SFIM','local_slope'],endpoint='Direct native-resolution integral of measured narrow-NIR, uniform nominal receiver. Intersect valid masks across every reconstruction and kernel. Compute each field median over phases and report the full range in all fields. Also report cut fractions and within-field texture thirds.',comparison='Compare area vs cubic with the detail observations fixed. Report alongside the separate same-budget product comparison. Original thresholds unchanged.',script_sha256=sha(Path(__file__))),indent=2))
def field(rec,cohort):
    band,grid=optical.load_airborne(rec);tf,crs=grid[1:];side=int(min(grid[0])*tf.a//20)
    coarse=((side,side),Affine(20,0,tf.c,0,-20,tf.f),crs)
    fine=((2*side,2*side),coarse[1]*Affine.scale(.5),crs)
    narrow=optical.area_at(band['Sentinel-2B:B8A'],grid,coarse)
    wide=optical.area_at(band['Sentinel-2B:B08'],grid,fine)
    wm=parent_mean(wide);good=(narrow>.03)&(wm>.03)
    ratio,_=conserved_sharpen(wide,fine,narrow,coarse);sfim=lift(narrow)*np.divide(wide,lift(wm),where=lift(good),out=np.full_like(wide,np.nan))
    ls=np.where(lift(good),lift(narrow)+lift(local_slope(wm,narrow))*(wide-lift(wm)),np.nan)
    arrays={'coarse':(narrow,coarse),'ratio':(ratio,fine),'parent_SFIM':(sfim,fine),'local_slope':(ls,fine)}
    rows=[]
    for dy,dx in product(optical.PHASES,repeat=2):
        n=int((side*20-max(dx,dy))//30);dest=((n,n),Affine(30,0,tf.c+dx,0,-30,tf.f-dy),crs)
        truth=optical.area_at(band['Sentinel-2B:B8A'],grid,dest)
        vals={}
        for name,(a,sg) in arrays.items():
            vals[(name,'area')]=optical.area_at(a,sg,dest)
            for k in ('bilinear','cubic'):vals[(name,k)]=optical.remap(a,sg[1],crs,*dest,getattr(Resampling,k))
        mask=np.logical_and.reduce([np.isfinite(truth),*[np.isfinite(v) for v in vals.values()]])
        if not mask.any():continue
        texture=optical.area_at(abs(wide-lift(wm)),fine,dest);avail=mask&np.isfinite(texture);lo,hi=np.quantile(texture[avail],[1/3,2/3])
        y,x=np.indices((n,n));contained=lambda z:20*(np.floor((z+30)/20)-np.ceil(z/20))
        cut=1-contained(dx+30*x)*contained(dy+30*y)/900
        strat={'all':mask,'fraction 5/9':mask&(cut<.7),'fraction 1':mask&(cut>=.7),'high texture':avail&(texture>hi),'mid texture':avail&(texture>lo)&(texture<=hi),'low texture':avail&(texture<=lo)}
        for level,idx in strat.items():
            if not idx.any():continue
            for (name,k),val in vals.items():
                error=val[idx]-truth[idx]
                rows.append(dict(cohort=cohort,field=rec['identifier'],dx=dx,dy=dy,stratum=level,receivers=int(idx.sum()),reconstruction=name,kernel=k,mae=np.abs(error).mean(),rmse=np.sqrt(np.mean(error**2))))
    return rows
def main():
    assert (S/'SUBSTITUTION_SCOPE.json').is_file()
    rows=[]
    for folder,mask,co in [(WORK/'new/airborne','*_results.json','development'),(F/'strong/registered_flights','*_intake.json','frozen_external')]:
        for p in sorted(folder.glob(mask)):
            rec=json.loads((folder/json.loads(p.read_bytes())['receipt']).read_bytes());rows.extend(field(rec,co))
    t=pd.DataFrame(rows);t.to_csv(S/'phase_errors.csv',index=False)
    g=t.groupby(['cohort','field','stratum','reconstruction','kernel'],as_index=False).agg(phases=('mae','size'),mae=('mae','median'),rmse=('rmse','median'));g.to_csv(S/'field_errors.csv',index=False)
    r=g[g.reconstruction=='ratio'].pivot(index=['cohort','field','stratum'],columns='kernel',values='mae').reset_index()
    for k in ('bilinear','cubic'):r['area_gain_vs_'+k]=1-r.area/r[k]
    r.to_csv(S/'receiver_contrasts.csv',index=False)
    print(r.query("cohort=='frozen_external' and stratum=='all'").to_string(index=False),flush=True)
if __name__=='__main__':protocol() if '--record' in sys.argv else main()
