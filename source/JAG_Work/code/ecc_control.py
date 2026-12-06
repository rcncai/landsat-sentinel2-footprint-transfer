"""Post-disclosure conventional translation benchmark on the 23 measured PAN pairs."""
import sys
import cv2
import numpy as np
import pandas as pd
from statistics import fmean
from recover import ROOT,WORK
sys.path.insert(0,str(ROOT/'scripts'))
import hls_v8_registration_benchmark as b


def ecc(a,s,mask):
    y,x=np.where(mask); box=np.s_[y.min():y.max()+1,x.min():x.max()+1]; keep=mask[box]
    fields=[np.where(keep,v[box],0).astype(np.float32) for v in (a,s)]
    cc,m=cv2.findTransformECC(*fields,np.eye(2,3,dtype=np.float32),cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-6),keep.astype(np.uint8),5)
    # OpenCV returns target-to-source sampling coordinates, while the archive stores source motion.
    return np.clip(-np.array([m[1,2],m[0,2]])*15.,-19.5,19.5)


def run():
    old=b.trial.PRIOR; groups=[((old.data.INPUTS,'dates'),(old.geometry.OUT,'dates'),(old.geometry.LANDSAT,'records'),(old.cohort.QUALITY,'records')),((b.trial.inputs.INPUTS,'dates'),(b.trial.measured.OUT,'dates'),(b.trial.inputs.INPUTS,'dates'),(b.trial.inputs.quality.OUT,'records'))]; rows=[]
    for i,group in enumerate(groups):
        cases,shifts,native,quality=[b.trial.inputs.by_date(b.trial.inputs.read(p)[k]) for p,k in group]
        for key,g in shifts.items():
            if g['status']!='scored_geometry': continue
            c=cases[key]; l=native[key]; green=g['sentinel_visible']
            if i:
                v=g['native_visible_geometry_receipts'];c=c|{'raw_native_assets':c['raw_native_assets']|{'B04':v['B04']}}; l=c['native_oli'];green=v['B03']
            sam,vis,pg=b.representations(c,g,l,green); common=np.logical_and.reduce([np.isfinite(a) for a in (vis,*(x for pair in sam for x in pair))]); frame=b.asset(c['layers'],'s','Fmask')[1]; cut=frame[1].f+frame[1].e*frame[0][0]*.5; north=pg[1].f+pg[1].e*(np.indices(common.shape)[0]+.5)>cut
            methods={}; failures=[]
            for name,pair in zip(('area','cubic'),sam):
                for kind in ('Powell','ECC'):
                    moves=[]
                    for half in (True,False):
                        mask=common&(north!=half)
                        try: move=ecc(*pair,mask) if kind=='ECC' else b.F.fit_shift(*pair,mask)[0]*15.
                        except cv2.error: failures.append(name+'_'+kind); break
                        moves.append({b.SHIFT:move.tolist()})
                    if len(moves)==2: methods[name+'_'+kind]=moves
            held=b.G.independent.independent_swir2(b.G.swir.raster_inputs(c)[b.G.swir.SWIR2],methods,b.G.anchors.anchor_support(quality[key]),frame)
            rows.append({'area':key[0],'day':key[1],'failed':','.join(failures),'opencv':cv2.__version__,**{n:fmean(h['loss'][n] for h in held) for n in methods}})
    pd.DataFrame(rows).to_csv(WORK/'new/ecc_geometry.csv',index=False)


if __name__=='__main__': run()
