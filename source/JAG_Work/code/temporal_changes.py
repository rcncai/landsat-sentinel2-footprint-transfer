"""Observed two-endpoint changes between successive paired overpasses, on identical cells."""
from itertools import pairwise
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pyproj import Transformer
from recover import ROOT, WORK
sys.path.insert(0,str(ROOT/'scripts'))
from hls_v6_area_nirv_intervals import PIXELS_PER_90M_CELL


def main():
    root=WORK/'new/full_replay/arrays'; result=[]; methods=['L30','HLS','A','B','G15','G1','G2','R']
    for region in ('central_uruguay','middle_ebro'):
        for p1,p2 in pairwise(sorted(root.glob(region+'_*.npz'))):
            with np.load(p1) as f,np.load(p2) as g:
                np.testing.assert_equal(f['affine'],g['affine']); x0,y0=f['affine'][[2,5]]; probe=np.array([[x0,y0],[x0+4800,y0],[x0,y0-4800],[x0+4800,y0-4800]]); tr=Transformer.from_crs(f['crs_wkt'].item(),g['crs_wkt'].item(),always_xy=True); np.testing.assert_allclose(np.column_stack(tr.transform(*probe.T)),probe,atol=1e-6,rtol=0)
                keys,i,j=np.intersect1d(f['keys'],g['keys'],assume_unique=True,return_indices=True); xy=f['coordinates'][i]; np.testing.assert_array_equal(xy,g['coordinates'][j]); _,gr=np.unique(xy//3,axis=0,return_inverse=True); n=np.bincount(gr); valid=n>=PIXELS_PER_90M_CELL
                if not valid.any(): continue
                for index in ('NIRv','NDVI'):
                    first=f['value_30m'][i];last=g['value_30m'][j]
                    if index=='NDVI': first=first/f['narrow_30m'][i];last=last/g['narrow_30m'][j]
                    # The ecological change reference uses L30 at both dates, observed on precisely the same cells.
                    delta=np.column_stack([(np.bincount(gr,weights=v)/n)[valid] for v in (last-first).T]); obs=delta[:,0]
                    for k,method in enumerate(methods[1:],1):
                        e=delta[:,k]-obs; result.append({'area':region,'first':p1.stem[-10:],'last':p2.stem[-10:],'days':(pd.Timestamp(p2.stem[-10:])-pd.Timestamp(p1.stem[-10:])).days,'index':index,'method':method,'cells_90m':len(e),'pixels':int(n[valid].sum()),'mae':np.abs(e).mean(),'rmse':np.sqrt((e**2).mean()),'change_direction_disagreement':np.mean(np.sign(delta[:,k])!=np.sign(obs))})
    pd.DataFrame(result).to_csv(WORK/'new/two_endpoint_changes.csv',index=False)


if __name__=='__main__': main()
