"""Ingest authenticated source layers, then issue held-out predictions only after selection."""
import json,sys,time
from contextlib import redirect_stdout
from io import StringIO
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from preregister import F,ROOT,sha
import nasa
import nasa_pipeline as intake
from strong_product import process as compare,STORE,BASE,OUT
import score_external
def main():
    lock=json.loads((F/'strong/SELECTION_LOCK.json').read_bytes())
    for p,h in lock['code'].items():assert sha(ROOT/p)==h,p
    assert lock['method']=='path_only'
    attempts=Counter();done=set()
    dates=list(nasa.nav().itertuples())
    selected=[r for r in dates if (path:=BASE/'status'/f'{r.area}_{r.day}_qualify.json').exists() and json.loads(path.read_bytes())['stage']=='source_qualified']
    for cycle in range(160):
        # Calling crop rather than rewriting the visible browser download list
        # preserves a stable queue while downloads are in flight.
        for row in selected:
            k=f'{row.area}_{row.day}'
            if k in done:continue
            req=[(side,band) for side in ('l','s') for band in set(nasa.LAYERS[side]+nasa.ADDITIONAL[side])]
            if not all(nasa.fullfile(row.L30 if side=='l' else row.S30,band) is not None for side,band in req):continue
            for side,band in req:nasa.crop(row,side,band)
            status=BASE/'status'/(k+'_optical.json')
            if not status.exists() or (json.loads(status.read_bytes())['stage'] in ('source_error','incomplete_hls_windows') and attempts[k]<3):
                attempts[k]+=1
                # The same adapters used in qualification, with archived originals for all HLS bands.
                from unittest.mock import patch
                ext=intake.ext; normal=ext.I.crop
                def choose(a,d,s,b,item,token,**kw):return (intake.local_crop if item['id'].startswith('HLS.') else normal)(a,d,s,b,item,token,**kw)
                with patch.object(ext.I,'masked_grid_crop',intake.local_crop),patch.object(ext.I,'crop',choose),patch.object(ext.I,'credentials',lambda rows:{}):
                    intake.process((row,'optical'))
            if not status.exists():continue
            stage=json.loads(status.read_bytes())['stage']
            if stage=='geometry_ready':
                cp=BASE/'cases'/(k+'.json');score_external.run(cp)
                state=json.loads((OUT/(k+'.json')).read_bytes())
                if state['state']=='scored' and not (STORE/(k+'_timing.csv')).exists():compare(OUT/(k+'.npz'))
                done.add(k)
            elif stage not in ('source_error','incomplete_hls_windows') or attempts[k]>=3:
                done.add(k)
        if len(done)==len(selected):break
        if len(sys.argv)>1 and sys.argv[1]=='once':break
        time.sleep(12)
    print('Completed intake for',len(done),'of',len(selected),'source-qualified scenes',flush=True)
if __name__=='__main__':main()
