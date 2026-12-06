"""Hold support size, estimator, computational grid and training pixels fixed across four grid origins."""
import json
from statistics import fmean
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from affine import Affine
from rasterio.enums import Resampling
from recover import ROOT,WORK
sys.path.insert(0,str(ROOT/'scripts'))
import hls_v8_registration_benchmark as b


def calculate(case,saved,native,qa,green):
    F=b.F; visible,coarse,msi,mg=F.native_visible(case,green,native); image,pg=F.open_raster(saved['panchromatic'],'p_bands',1); flags,fg=F.open_raster(saved['panchromatic'],'p_mask',1); assert pg==fg
    pan=np.where((flags==0)&(image>0),image*.0001,np.nan); fields={}
    for dx,dy in ((0,0),(15,0),(0,15),(15,15)):
        origin=(coarse[0],Affine.translation(dx,-dy)*coarse[1],coarse[2]); name=f'x{dx}_y{dy}'
        fields[name]=[F.hp(F.on_grid(F.on_grid(data,source,origin,Resampling.average),origin,pg,Resampling.bilinear)) for data,source in ((pan,pg),(msi,mg))]
    common=np.logical_and.reduce([np.isfinite(a) for row in fields.values() for a in row]); frame=b.asset(case['layers'],'s','Fmask')[1]; cut=frame[1].f+frame[1].e*frame[0][0]*.5; north=pg[1].f+pg[1].e*(np.indices(common.shape)[0]+.5)>cut
    shifts={name:[{b.SHIFT:(15*F.fit_shift(*v,common&(north!=held))[0]).tolist()} for held in (True,False)] for name,v in fields.items()}
    sw=b.G.independent.independent_swir2(b.G.swir.raster_inputs(case)[b.G.swir.SWIR2],shifts,b.G.anchors.anchor_support(qa),frame); assert len(sw)==2
    return [{'area':case['area'],'day':case['day'],'origin':name,'swir2_mae':fmean(v['loss'][name] for v in sw),'training_common':int(common.sum())} for name in fields]


def main():
    old=b.trial.PRIOR; earlier=((old.data.INPUTS,'dates'),(old.geometry.OUT,'dates'),(old.geometry.LANDSAT,'records'),(old.cohort.QUALITY,'records')); newer=((b.trial.inputs.INPUTS,'dates'),(b.trial.measured.OUT,'dates'),(b.trial.inputs.INPUTS,'dates'),(b.trial.inputs.quality.OUT,'records'));rows=[]
    for group in (earlier,newer):
        cases,shifts,native,quality=[b.trial.inputs.by_date(b.trial.inputs.read(p)[k]) for p,k in group]
        for key,g in shifts.items():
            if g['status']!='scored_geometry': continue
            c=cases[key]; l=native[key]; green=g['sentinel_visible']
            if group is newer:
                orig=g['native_visible_geometry_receipts']; c=c|{'raw_native_assets':c['raw_native_assets']|{'B04':orig['B04']}}; l=c['native_oli']; green=orig['B03']
            rows+=calculate(c,g,l,quality[key],green)
    pd.DataFrame(rows).to_csv(WORK/'new/grid_origin_dates.csv',index=False)


if __name__=='__main__': main()
