"""Apply archived intake to official LP DAAC windows. No held-out scoring at intake."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
from nasa import F,ROOT,WORK,BASE,DATA,CENTERS,nav,original_url,crop,dump,LAYERS,ADDITIONAL
from preregister import idtime
sys.path.insert(0,str(WORK/'code'))
import external_satellite as ext

reg=F/'registry'
meta=json.loads((reg/'original_footprints.json').read_bytes())
meta.update({i['id']:i for i in json.loads((reg/'alternative/catalogue.json').read_bytes())})
def record(row):
    def info(side,scene):
        p=DATA/'layers'/(scene+'.Fmask.json')
        tags=json.loads(p.read_bytes())['source_tags']
        platform=tags['SPACECRAFT_NAME'].lower() if side=='s' else 'landsat-8' if tags['LANDSAT_PRODUCT_ID'].startswith('LC08_') else 'other'
        assert platform in ('sentinel-2a','sentinel-2b','landsat-8')
        return dict(id=scene,properties={'datetime':meta[scene]['start'],'platform':platform,'eo:cloud_cover':float(meta[scene]['cloud'])},
                    assets={b:{'href':original_url(scene,b)} for b in set(LAYERS[side]+ADDITIONAL[side])})
    l,s=info('l',row.L30),info('s',row.S30)
    rec=dict(area=row.area,day=row.day,landsat=row.L30,sentinel=row.S30,landsat_platform=l['properties']['platform'],sentinel_platform=s['properties']['platform'],
             nominated_gap_minutes=row.max_gap_min,center_lon_lat=list(CENTERS[row.area]),rank=[row.cloud_sum,row.max_gap_min,row.L30,row.S30],cohort=row.cohort)
    return rec,{row.L30:l,row.S30:s}
def local_crop(area,day,side,band,item,tokens,**kwargs):
    row=SimpleNamespace(area=area,day=day,L30=item['id'],S30=item['id'])
    rec=crop(row,side,band)
    if rec is None:return dict(side=side,band=band,status='unavailable',source=original_url(item['id'],band),error='awaiting_original_download')
    return {k:rec[k] for k in ('side','band','status','path','sha256','bytes','source')}
def source_header(area,row,l30,tokens):
    scene=l30['id'];p=DATA/'layers'/(scene+'.Fmask.json')
    tags=json.loads(p.read_bytes())['source_tags']
    names,times=tags['LANDSAT_PRODUCT_ID'].split(';'),tags['SENSING_TIME'].split(';')
    options=[(name.strip(),(pd.Timestamp(t.strip())-idtime(scene)).total_seconds()) for name,t in zip(names,times,strict=True)]
    chosen,seconds=min(options,key=lambda pair:abs(pair[1]))
    ok=abs(seconds)<2 and chosen.endswith('_T1')
    return dict(area=area,day=row['day'],hls_l30=scene,hls_s30=row['sentinel'],l30_provider_header=original_url(scene,'Fmask'),original_hls_landsat_header={k:tags[k] for k in ('LANDSAT_PRODUCT_ID','SENSING_TIME')},
                status='available_exact_tier1' if ok else 'not_exact_hls_tier1',level1_candidates=[{'level1_scene':chosen,'sensing_difference_seconds':seconds}] if ok else [])
def process(item):
    row,action=item; p=BASE/'status'/f'{row.area}_{row.day}_{action}.json'
    state=DATA/'mask_states'/(row.area+'_'+row.day+'.json')
    if not state.exists() or not json.loads(state.read_bytes())['potential']:return
    if p.exists():
        prev=json.loads(p.read_bytes())
        if prev['stage'] not in ('source_error','awaiting_ancillary','need_hls_spectral','incomplete_hls_windows','awaiting_green'):return
    rec,atlas=record(row)
    try:
        if action=='qualify':
            if not all((DATA/'layers'/(scene+'.'+b+'.json')).exists() for scene in atlas for b in ('VZA','SZA')):return
            result=ext.qualify(rec,atlas,{})
        else:
            qp=ext.path(rec,'qualify')
            if not qp.exists():return
            q=json.loads(qp.read_bytes())
            if q['stage']!='source_qualified':return
            if not all((DATA/'layers'/(scene+'.'+b+'.json')).exists() for side,scene in [('l',row.L30),('s',row.S30)] for b in set(LAYERS[side]+ADDITIONAL[side])):return
            for b in ('Fmask','B04'):
                u=json.loads((DATA/'layers'/(row.L30+'.'+b+'.json')).read_bytes())['source_tags']
                assert all(q['records']['exact_source_header']['original_hls_landsat_header'][k]==u[k] for k in ('LANDSAT_PRODUCT_ID','SENSING_TIME'))
            result=ext.optical(rec,atlas,{},q)
    except Exception as exc:
        import traceback
        result={'stage':'source_error','detail':ext.note(exc),'type':type(exc).__name__,'trace':ext.note(traceback.format_exc().splitlines()[-2])}
        if 'Unavailable HLS layer s/B03' in str(exc):result['stage']='awaiting_green'
    dump(p,rec|result);print(row.area,row.day,result['stage'],str(result.get('detail',''))[:75],flush=True)
def main(action):
    normal=ext.I.crop
    def choose(a,d,s,b,item,token,**kw):
        return (local_crop if item['id'].startswith('HLS.') else normal)(a,d,s,b,item,token,**kw)
    with patch.object(ext.quality,'crop',local_crop),patch.object(ext.I,'masked_grid_crop',local_crop),patch.object(ext.I,'crop',choose),patch.object(ext.I,'credentials',lambda rows:{}),patch.object(ext.original_hls,'stable_source',source_header):
        with ThreadPoolExecutor(4) as pool:list(pool.map(process,[(r,action) for r in nav().itertuples()]))
if __name__=='__main__':main(sys.argv[1])
