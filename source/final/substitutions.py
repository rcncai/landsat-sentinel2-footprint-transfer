"""Supplementary single-component replacements under the frozen reduced predictor."""
import json,sys,time
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from rasterio.enums import Resampling
from preregister import F,ROOT
from strong_product import area,prepare,fit,estimate_ratio,OUT,BASE,STORE,scores
from strong_flight import local_slope
from factorial import trial
DEST=F/'strong/substitutions';DEST.mkdir(exist_ok=True)
def builder(kind):
    def reconstruct(wide,wide_grid,narrow,narrow_grid):
        def onto(x,src,dst,alg):return area.remap(x,src[1],src[2],*dst,alg)
        wm=onto(wide,wide_grid,narrow_grid,Resampling.average)
        good=np.isfinite(wm+narrow)&(wm>.03)&(narrow>.03)
        slope=local_slope(wm,narrow) if kind=='local_regression' else np.ones_like(narrow)
        slope=np.where(good,slope,np.nan)
        shift=onto(narrow-slope*wm,narrow_grid,wide_grid,Resampling.nearest)
        val=shift+wide*onto(slope,narrow_grid,wide_grid,Resampling.nearest)
        check=onto(val,wide_grid,narrow_grid,Resampling.average);ok=good&np.isfinite(check)
        er=abs(check[ok]-narrow[ok]).max();assert er<=1e-6
        return val,dict(actual_native_support_cells=int(ok.sum()),max_20m_recombination_error=float(er))
    return reconstruct
def evaluate(p):
    rec=json.loads((BASE/'cases'/(p.stem+'.json')).read_bytes());case,g=rec['case'],rec['geometry']['offsets']
    state=json.loads(p.with_suffix('.json').read_bytes())
    with np.load(p) as z:y,x,t,donors=z['rows'],z['cols'],z['target'],z['donors']
    qid=2*(y>=80)+(x>=80)
    base=prepare(case,g[trial.PRIOR.geometry.PAN],'area')
    raw,truth,grid,zero,_,common=base[:6]
    row,col=np.indices(common.shape);part=2*(row>=80)+(col>=80).astype(int)
    cases=[('reduced_visible30','native_30m_visible_geometry',None),('reduced_swir_visible','visible_and_swir1_mean_geometry',None),('reduced_pan15','original_15m_pan',None),('reduced_HP','same_pan_at_30m','additive'),('reduced_local_regression','same_pan_at_30m','local_regression'),('visible_local_regression','native_30m_visible_geometry','local_regression')]
    records=[]
    canonical=area.native.conserved_sharpen
    codes={'native_30m_visible_geometry':'whole_area_visible_30m_displacement','visible_and_swir1_mean_geometry':'whole_area_equal_mean_swir1_visible_displacement','original_15m_pan':'whole_area_identical_estimator_native_15m_pan'}
    for name,direction,detail in cases:
        if codes.get(direction) in state['fallbacks']:continue
        with patch.object(area.native,'conserved_sharpen',builder(detail) if detail else canonical):
            prep=prepare(case,g[direction],'area')
        for q in np.unique(qid):
            sel=qid==q;receiver=common&(part==q);assert np.array_equal(np.column_stack(np.where(receiver)),np.column_stack((y[sel],x[sel])))
            pts=fit.thin(common&(distance_transform_edt(part!=q,sampling=30)>=600),8);pos=fit.space_filling_indices(pts,32);ties=tuple(v[pos] for v in pts)
            np.testing.assert_array_equal(np.unique(np.column_stack(ties),axis=0),np.unique(donors[donors[:,0]==q,1:],axis=0))
            weight=1/(1+(((zero[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
            _,_,comp,atm=prep[6][q//2];n=prep[10][q//2][0]
            a=fit.fit(n,atm,ties,receiver,truth[ties],weight);c=fit.fit(comp,atm,ties,receiver,truth[ties],weight)
            out=.5*(estimate_ratio(a,a,False)[0].clip(.00005,1.)+c.prediction.clip(.00005,1.))
            assert np.isfinite(out).all()
            records.append(dict(area=case['area'],day=case['day'],method=name,quadrant=q,pixels=len(out),**scores(out,t[sel])))
    pd.DataFrame(records).to_csv(DEST/(p.stem+'.csv'),index=False)
def main():
    assert (F/'strong/SELECTION_LOCK.json').exists()
    shard=int(sys.argv[1]) if len(sys.argv)>1 else 0
    n=int(sys.argv[2]) if len(sys.argv)>2 else 1
    for p in sorted(OUT.glob('*.npz'))[shard::n]:
        if (STORE/(p.stem+'_timing.csv')).exists() and not (DEST/(p.stem+'.csv')).exists():
            evaluate(p);print(p.stem,flush=True)
if __name__=='__main__':main()
