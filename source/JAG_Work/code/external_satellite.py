"""Apply the original satellite intake and fixed predictor to a locked external sample."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
import shutil
import time
from threading import Lock
import requests

from catalogs import dump
from freeze import SITES, LOCK
from extension import EXTRA,SUP
from recover import WORK, ROOT, digest

sys.path.insert(0,str(ROOT/'scripts'))
import hls_v6_landsat8_c1_prospective_trial as trial
import hls_v6_landsat8_collection1_source as archive
import hls_v6_landsat8_c1_c2_native_ties as ties
import hls_v6_landsat8_c1_quality_geometry as qualityfix
import hls_v6_prospective_quality as quality
import hls_v6_area_native_fresh_screen as fresh
import hls_v6_area_temporal_coverage as original_hls
from hls_v5_products import credentials

BASE=WORK/'new'/'external_satellite'; I=trial.inputs
FOLDERS=('quality','native_ties','pan_original','pan_aligned','sen2cor','spatial','hls','normalized_hls','oli_visible','blind_visible_recovery','evaluation_grid_pan','cases','status','catalogs')
for f in FOLDERS: (BASE/f).mkdir(exist_ok=True,parents=True)
SITES=SITES|EXTRA
quality.DATA=BASE/'quality'; quality.recent.AREAS=SITES; quality.crop=fresh.masked_grid_crop
qualityfix.DATA=BASE/'quality'; ties.DATA=BASE/'native_ties'; ties.official.STAC_RECORDS=BASE/'catalogs'; ties.earlier.DATA=BASE/'pan_original'
I.aligned_pan.DATA=BASE/'pan_aligned'; I.DATA=BASE; trial.measured.DATA=BASE/'evaluation_grid_pan'
I.native_ties.WIDE=BASE/'native_ties'/'wider'; I.native_ties.WIDE.mkdir(exist_ok=True)

# Reuse the provider-issued temporary token within its lifetime. Respect the server's retry interval.
_get=requests.get; token_cache={}; token_lock=Lock()
def fetch(url,**options):
    def retry():
        for index in range(4):
            try:
                response=_get(url,**options)
                if response.status_code not in (429,500,502,503,504) or index==3: return response
                delay=response.headers.get('Retry-After',''); response.close(); time.sleep(int(delay) if delay.isdecimal() else 8*(index+1))
            except requests.RequestException:
                if index==3: raise
                time.sleep(1+index)
    if '/api/sas/v1/token/' not in url: return retry()
    with token_lock:
        if url not in token_cache:
            res=retry()
            if res.ok: token_cache[url]=res
            return res
        return token_cache[url]
requests.get=fetch


def note(ex):
    # Public asset paths are retained in receipts. Query strings may contain short-lived SAS tokens.
    return re.sub(r'\?[^\s\"\']+','?…',str(ex))[:360]


def path(row, tag): return BASE/'status'/f"{row['area']}_{row['day']}_{tag}.json"


def qualify(row, atlas, token):
    center=SITES[row['area']]; a=row['area']; l,s=atlas[row['landsat']],atlas[row['sentinel']]
    anc=quality.collect((row,l,s),token)
    if anc['ancillary_qualification']['status']!='ok' and center[1]<0:
        try: anc=qualityfix.recover(anc,center)
        except (ValueError,KeyError): pass
    if anc['ancillary_qualification'].get('possible_held_quadrants',0)==0:
        return {'stage':'HLS_QA','detail':anc['ancillary_qualification'],'records':anc}
    header=original_hls.stable_source(a,row,l,token)
    if not header['level1_candidates']: return {'stage':'no_exact_source_header','detail':header,'records':anc}
    options=[v for orig in header['level1_candidates'] if (v:=archive.public_scene(orig['level1_scene'])) is not None]
    if not options: return {'stage':'no_public_same_scene_pan','detail':header,'records':anc}
    anc.update(exact_source_header=header,collection1_candidates=options)
    def align(info):
        try: return ties.align_blind(info,center)
        except ValueError as ex:
            return I.native_ties.recover(info,{'area':a,'day':row['day'],'reason':str(ex),'status':'failed'},center)
    exact=align(anc)
    if exact['status']!='actual_independent_native_blue_green_test': return {'stage':'C1_C2_alignment','detail':exact,'records':anc}
    pan=I.aligned_pan.prepare(exact)
    native=I.find_original(row,center=center,directory=BASE/'sen2cor'); provider='planetary_computer'
    if native is None:
        native=I.public_msi_item(row,center,s); provider='earth_search'
    if native is None: return {'stage':'no_matched_native_MSI','detail':'No exact tile, platform and sensing time','records':anc}
    item_path=BASE/'catalogs'/f"{a}_{row['day']}_MSI.json"; dump(item_path,native)
    rec={'catalogue':item_path.relative_to(ROOT).as_posix(),'sha256':digest(item_path),'provider':provider}
    if provider=='earth_search': rec['green_check']=I.green_check(row,center,atlas,native)
    return {'stage':'source_qualified','records':anc,'exact':exact,'pan':pan,'native':rec}


def optical(row,atlas,token,qualification):
    if qualification['stage']!='source_qualified': return {'stage':'ineligible','detail':qualification['stage']}
    rec=qualification['native']; native=json.loads((ROOT/rec['catalogue']).read_bytes()); exact=qualification['exact']
    record=row|{'landsat_level1_scene':exact['level1_id_in_hls_source_header']}
    # The original southern-grid repair reads the local Fmask affine as its anchor.
    for layer in qualification['records']['layers']:
        if layer['status']=='ok':
            dest=BASE/'hls'/f"{row['area']}_{row['day']}_{layer['side']}_{layer['band']}.tif"
            if not dest.exists(): shutil.copyfile(ROOT/layer['path'],dest)
            assert digest(dest)==layer['sha256']
    prior=path(row,'optical'); logged=json.loads(prior.read_bytes()) if prior.exists() else {}
    if rec['provider']=='planetary_computer' and '429' in str(logged.get('detail','')):
        equivalent=I.public_msi_item(row,SITES[row['area']],atlas[row['sentinel']])
        if equivalent is not None:
            # Same acquisition independently served by Element 84. Verify the provider's radiometric offset on green.
            cache=BASE/'catalogs'/f"{row['area']}_{row['day']}_earthsearch.json"; dump(cache,equivalent)
            alt=I.green_check(row,SITES[row['area']],atlas,equivalent)
            rec={'provider':'earth_search','catalogue':cache.relative_to(ROOT).as_posix(),'sha256':digest(cache),'green_check':alt};native=equivalent
    n_token=I.tokens([native]) if rec['provider']=='planetary_computer' else {}
    case=I.optical_day(record,qualification['records'],atlas,token,(rec,native),n_token,exact)
    if case['status']!='ok': return {'stage':case['status'],'detail':case.get('failed')}
    p=trial.measured.estimate(case,qualification['pan'],qualification['records'])
    cpath=BASE/'cases'/f"{row['area']}_{row['day']}.json"; dump(cpath,{'case':case,'geometry':p,'ancillary':qualification['records']})
    return {'stage':'geometry_ready','case':cpath.relative_to(ROOT).as_posix(),'sha256':digest(cpath)}


def main(action):
    extended=action.endswith('_additional'); action=action.replace('_additional','')
    selected=json.loads((WORK/'sources'/('additional_pairs.json' if extended else 'pair_selection.json')).read_bytes()); assert selected['freeze_sha256']==digest(SUP if extended else LOCK)
    ids={row[k] for group in selected['selected'].values() for row in group for k in ('landsat','sentinel')}
    atlas={r['id']:r for p in (WORK/'sources').glob('stac_jag_*.json') for r in json.loads(p.read_bytes())['records'] if r['id'] in ids}
    rows=[r for group in selected['selected'].values() for r in group]; token=credentials([(r['day'],0,atlas[r['landsat']],atlas[r['sentinel']]) for r in rows]);
    def process(r):
        out=path(r,action)
        if out.exists():
            old=json.loads(out.read_bytes()); missing=old['stage']=='HLS_QA' and old.get('detail',{}).get('status')=='missing_ancillary'
            if old['stage'] not in ('source_error','no_exact_source_header','incomplete_hls_windows','ineligible') and not missing:return
        try:
            if action=='qualify': result=qualify(r,atlas,token)
            else: result=optical(r,atlas,token,json.loads(path(r,'qualify').read_bytes()))
        except Exception as ex: result={'stage':'source_error','exception':type(ex).__name__,'detail':note(ex)}
        dump(out,r|result); print(r['area'],r['day'],result['stage'],str(result.get('detail',''))[:95],flush=True)
    with ThreadPoolExecutor(4) as pool: list(pool.map(process,rows))


if __name__=='__main__': main(sys.argv[1])
