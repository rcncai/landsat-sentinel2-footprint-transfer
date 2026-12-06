"""Offline archive verification. Run from the extracted archive with Python 3.11+."""
import argparse, csv, json, sys, subprocess, tempfile
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from recover import ROOT,WORK,digest
def verify_convolution(row):
    path=ROOT/row['path']; assert digest(path)==row['sha256']
    with np.load(path,allow_pickle=False) as z:
        raw=z['raw']; reflectance=raw.astype(np.float32)*float(z['scale'])+float(z['offset'])
        valid=np.isfinite(reflectance)&(raw!=z['ignore_value'])&(reflectance>=0)&(reflectance<=1.2)
        weights=z['integration_weights']; np.testing.assert_allclose(weights.sum(axis=1),1.,atol=1e-12,rtol=0)
        values=np.einsum('ijk,bk->ijb',np.where(valid,reflectance,0.),weights)
        missing=np.einsum('ijk,bk->ijb',(~valid).astype(float),weights)
        result=np.divide(values,1.-missing,out=np.full_like(values,np.nan),where=missing<=.001)
        np.testing.assert_array_equal(result.astype(z['bands'].dtype),z['bands'])
def run(full=False):
    ids=list(csv.DictReader((ROOT/'ARCHIVE_SHA256.csv').open(encoding='utf-8-sig')))
    for r in ids:
        p=ROOT/r['path']; assert p.is_file() and digest(p)==r['sha256'],r['path']
    hist=WORK/'baseline/repro'; tmp=ROOT/'tmp';tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as raw:
        out=Path(raw); cmd=lambda args:subprocess.run([sys.executable,'-B',*map(str,args)],cwd=ROOT,check=True)
        from figure_one import render
        render(out/'Figure_1.pdf')
        print('Figure 1 generated from both external date scores and paired contrasts.', flush=True)
        jobs=ThreadPoolExecutor(3)
        runs=[jobs.submit(cmd,[WORK/'code/verify_receivers.py',k,out/('receiver_'+str(k))]) for k in range(3)] if full else []
        cmd([hist/'replay.py','--root',hist/'source','--out',out/'scores'])
        assert json.loads((out/'scores/REPLAY.json').read_bytes())==json.loads((hist/'tables/REPLAY.json').read_bytes())
        args=[hist/'predictor/frozen_predictor.py','--workspace',ROOT,'--out',out/'predictor','--mode','portable']
        if not full:
            args[2]=hist/'predictor/sample'
            args+=['--fixture',hist/'predictor/expected/fixture_plan.json']
        cmd(args)
        from aviris_extension import field
        import pandas as pd
        new=WORK/'new'; air=pd.read_csv(new/'analysis/new_airborne_fields.csv')
        for rec in air.itertuples():
            row=json.loads((new/'airborne'/rec.receipt).read_bytes());verify_convolution(row);val=field(row)
            vals=[p['all']['estimates']['conserved_b08_detail']['spatial_only_error']['mae'] for p in val['phase_results']]
            np.testing.assert_allclose(np.median(vals),rec.detail_mae,atol=1e-11,rtol=0)
        cases=new/'external_satellite/cases';truth=new/'external_satellite/scored'
        if full:
            for task in runs:task.result()
            selected=list(cases.glob('*.json'))
        else:
            from verify_receivers import check
            selected=[cases/(sorted(truth.glob('*.npz'))[0].stem+'.json')];check(selected,out/'scored')
        jobs.shutdown()
        print('PASS',len(ids),'file hashes; historical statistics; original prediction; four airborne fields;',len(selected),'external case(s).',flush=True)
if __name__=='__main__':run('--full' in sys.argv)
