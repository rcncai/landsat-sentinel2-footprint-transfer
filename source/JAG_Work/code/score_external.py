"""Issue the locked historical methods without modifying them. Save pixel errors and folds."""
import json
import sys
import traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from recover import ROOT, WORK, digest
from factorial import trial,compute,scores,NAMES

BASE=WORK/'new'/'external_satellite'; OUT=BASE/'scored'; OUT.mkdir(exist_ok=True)


class HeldBands(trial.PRIOR.temporal.PixelMetrics):
    def __init__(self,predicted,truth):
        super().__init__(predicted,truth); self.bands=np.asarray(predicted).copy(); self.truth_bands=np.asarray(truth).copy()


def run(path):
    outfile=OUT/(path.stem+'.json')
    if outfile.exists() and json.loads(outfile.read_bytes()).get('state')!='error': return
    rec=json.loads(path.read_bytes()); case,g,qa=rec['case'],rec['geometry'],rec['ancillary']; area,day=case['area'],case['day']
    plan=trial.inputs.read(trial.inputs.PLAN); spectra=pd.read_csv(trial.PRIOR.scorer.route.REFERENCE)
    captured=[]; original=trial.new_method.radiometry.donor_predictions
    def checked(prep,q,ties,weights,labels,receiving):
        assert len(ties[0])==32 and not receiving[ties].any(); rr,cc=np.indices(receiving.shape); yy,xx=ties; partition=(2*(rr>=rr.shape[0]//2)+(cc>=rr.shape[1]//2))==q
        from scipy.ndimage import distance_transform_edt
        assert distance_transform_edt(~partition,sampling=30)[yy,xx].min()>=600
        captured.extend(zip(np.full(len(yy),q),yy,xx)); return original(prep,q,ties,weights,labels,receiving)
    base={'area':area,'day':day,'input_file_sha256':digest(path),'s30':case['sentinel'],'l30':case['landsat'],'platform':case['sentinel_platform']}
    try:
        with patch.object(trial.PRIOR.temporal,'PixelMetrics',HeldBands),patch.object(trial.new_method.radiometry,'donor_predictions',checked):
            detail,_=trial.new_method.issue(case,g,qa,spectra,plan)
        folds=detail['overlap_folds']; missing=detail.get('alternative_displacement_fallbacks',[])
        if not folds or NAMES['B'] in missing: result=base|{'state':'no_valid_B_receiver' if not folds else 'matched_geometry_fallback','fold_count':len(folds),'fallbacks':missing}
        else:
            raw,truth,grid,_,_,support,*_=trial.PRIOR.area.prepare_transfer(case,g['offsets'][trial.PRIOR.geometry.PAN]); yy,xx=np.indices(support.shape); part=2*(yy>=yy.shape[0]//2)+(xx>=xx.shape[1]//2)
            other=compute(case,g,detail,False); summaries=[r for r in other if r['method'] not in ('A','B','HLS')]; rr=[]; cc=[]; ybands=[]; values=[]
            for fold in folds:
                q=fold['quadrant']; saved=fold['limited_donor_scores']['32']; receiver=support&(part==q); y,x=np.where(receiver); target=truth[receiver]; assert len(target)==fold['n']; rr.extend(y); cc.extend(x); ybands.append(target); vv=[]
                for method,code in NAMES.items():
                    v=saved[code]; np.testing.assert_array_equal(v.truth_bands,target); sc=scores(v.bands,target)
                    for metric in ('red_mae','nir_mae','ndvi_mae','nirv_mae'): np.testing.assert_allclose(sc[metric],v[metric],rtol=0,atol=1e-11)
                    summaries.append({'area':area,'day':day,'quadrant':q,'pixels':len(y),'method':method,'budget':0 if method=='HLS' else 32,'buffer_m':600,**sc});vv.append(v.bands)
                values.append(np.stack(vv,axis=1))
            np.savez_compressed(OUT/(path.stem+'.npz'),target=np.vstack(ybands),prediction=np.concatenate(values),method=np.array(list(NAMES)),rows=rr,cols=cc,transform=np.array(grid[1])[:6],crs=grid[2].to_wkt(),donors=np.asarray(captured))
            result=base|{'state':'scored','folds':summaries,'fallbacks':missing,'qualified_quadrants':len(folds),'measured_donor_rows':len(captured),'held_pixels':len(rr)}
    except Exception as exc:
        result=base|{'state':'error','detail':str(exc),'trace':traceback.format_exc()}
    outfile.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(area,day,result['state'],result.get('held_pixels',''),str(result.get('detail',''))[:110],flush=True)


if __name__=='__main__':
    site=sys.argv[1] if len(sys.argv)>1 else '*'
    for p in sorted((BASE/'cases').glob(site+'_*.json')): run(p)
