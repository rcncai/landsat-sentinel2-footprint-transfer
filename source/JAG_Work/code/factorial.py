"""Cross offset path and ratio input on the original scoring population."""
from pathlib import Path
import json
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from recover import ROOT, WORK
sys.path.insert(0,str(ROOT/'scripts'))
import hls_v6_landsat8_c1_prospective_trial as trial
import hls_v6_area_average_attribution as factors
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_sedoo_pan_resolution_attribution import RAW, MATCHED

area=factors.area; fit=factors.fit; OUT=WORK/'new'
NAMES={'HLS':'official','A':area.AREA_NO_WARP,'B':MATCHED,'G15':RAW,'G1':'whole_area_visible_30m_displacement','G2':'whole_area_equal_mean_swir1_visible_displacement','R':'matched_area_ordinary_two_observation_ridge_bandwise_gain'}


def bands(y):
    red,nir=y.T; vi=(nir-red)/(nir+red); return np.stack((red,nir,vi,nir*vi),axis=1)


def scores(candidate,target):
    err=bands(candidate)-bands(target); assert np.isfinite(err).all()
    return {f'{name}_{metric}':float(v) for metric,s in [('mae',np.mean(abs(err),axis=0)),('rmse',np.sqrt(np.mean(err**2,axis=0)))] for name,v in zip(('red','nir','ndvi','nirv'),s)}


def contrast(prep,q,ties,inside,y,w,moved,ratio):
    _,_,coarse,atm=prep[6][q//2]; native,direct=prep[10][q//2] if moved else (prep[8],prep[9]); delta=atm if moved else prep[7]
    def solve(v,delta): return fit.fit(v,delta,ties,inside,y,w)
    companion=solve(coarse,atm); conserved=solve(native,delta)
    if ratio: return fit.predict(solve(direct,delta),conserved,companion)
    calibrated=estimate_ratio(conserved,conserved,False)[0].clip(.00005,1.)
    return .5*(calibrated+companion.prediction.clip(.00005,1.))


def compute(case,geo,detail,sensitivity):
    old=area.prepare_transfer(case,geo['offsets'][trial.PRIOR.geometry.PAN]); new=area.prepare_transfer(case,geo['offsets']['same_pan_at_30m'])
    raw,y,frame,zero,_,common=old[:6]; row,col=np.indices(frame[0]); partition=2*(row>=frame[0][0]//2)+(col>=frame[0][1]//2)
    out=[]
    for fold in detail['overlap_folds']:
        q=fold['quadrant']; region=partition==q; receiver=common&region; assert receiver.sum()==fold['n']; check=fold['limited_donor_scores'].get('32',{})
        if not check: continue
        distance=distance_transform_edt(~region,sampling=30.)
        for buffer in ((300,600,900) if sensitivity else (600,)):
            anchored=fit.thin(common&(distance>=buffer),8)
            for n in ((16,32,64) if sensitivity else (32,)):
                if len(anchored[0])<n: continue
                index=fit.space_filling_indices(anchored,n); ties=tuple(ax[index] for ax in anchored); assert not np.any(receiver[ties]) and distance[ties].min()>=buffer
                labels=y[ties]; weights=1/(1+(((zero[ties]-raw[ties])/[.003,.010])**2).mean(axis=1)); dest=y[receiver]; preds={}
                for name,prep,move,ratio in [('A',old,False,False),('B',new,True,True)]: preds[name]=contrast(prep,q,ties,receiver,labels,weights,move,ratio)
                if (buffer,n)==(600,32):
                    for name,prep,move,ratio in [('path_only',new,True,False),('ratio_only',old,False,True)]: preds[name]=contrast(prep,q,ties,receiver,labels,weights,move,ratio)
                    preds['HLS']=raw[receiver]; preds['median_offset']=(raw[receiver]+np.median(labels-raw[ties],axis=0)).clip(.00005,1.)
                    pred=[]
                    for j in range(2):
                        x=raw[ties][:,j]; co=np.linalg.lstsq(np.c_[x,np.ones(n)],labels[:,j],rcond=None)[0]; pred.append(raw[receiver][:,j]*co[0]+co[1])
                    preds['local_affine']=np.column_stack(pred).clip(.00005,1.)
                for method,v in preds.items():
                    sc=scores(v,dest)
                    if (buffer,n)==(600,32) and method in ('A','B','HLS'):
                        for k in ('red_mae','nir_mae','ndvi_mae','nirv_mae'): np.testing.assert_allclose(sc[k],check[NAMES[method]][k],rtol=0,atol=1e-11)
                    out.append({'area':case['area'],'day':case['day'],'quadrant':q,'pixels':len(dest),'budget':n,'buffer_m':buffer,'method':method,**sc})
    return out


def main():
    by=trial.inputs.by_date; rd=trial.inputs.read
    scored=by(rd(trial.OUT)['dates']); cases=by(rd(trial.inputs.INPUTS)['dates']); geo=by(rd(trial.measured.OUT)['dates']); result=[]
    for key,detail in scored.items():
        result.extend(compute(cases[key],geo[key],detail,True)); print(*key,len(result),flush=True)
    pd.DataFrame(result).to_csv(OUT/'factorial_and_budget_folds.csv',index=False)


if __name__=='__main__': main()
