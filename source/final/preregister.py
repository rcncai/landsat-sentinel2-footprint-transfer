"""Register the catalogue-only intake and estimands before any new error is opened."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

F = Path(__file__).resolve().parent
ROOT = F.parent
WORK = ROOT/'JAG_Work'
AREAS = {'T15TYK':'central_sands','T34TDT':'great_hungarian_plain'}
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def idtime(s):return datetime.strptime(s.split('.')[3],'%Y%jT%H%M%S').replace(tzinfo=timezone.utc)
def grid_key(s):return '.'.join(s.split('.')[:4])
def main():
    raw=json.loads((F/'candidate_source.json').read_bytes())
    old=pd.read_csv(WORK/'new/analysis/recruitment.csv',dtype=str)
    scores=old[old.final_state=='scored'];assert len(scores)==17
    prior=set(map(grid_key,[*old.L30,*old.S30]))
    # Search prior actual source IDs in all site-qualified and scored historical records.
    files=[p for path in [ROOT/'results',WORK/'baseline/repro/source',WORK/'baseline_reruns',WORK/'new/external_satellite/scored']
           for p in path.rglob('*') if p.is_file() and p.suffix.lower() in {'.json','.csv'}]
    import re
    pattern=re.compile(rb'HLS\.[LS]30\.T(?:15TYK|34TDT)\.20(?:18|19)\d{3}T\d{6}')
    exposed={}
    for p in files:
        for k in set(pattern.findall(p.read_bytes())):exposed.setdefault(k.decode(),set()).add(p.relative_to(ROOT).as_posix())
    rows=[]; all_input=[]
    for tile,area in AREAS.items():
        group=[]
        for day,alternatives in raw['sites'][tile].items():
            ranked=[]
            for pair in alternatives:
                l,s=pair['landsat'],pair['sentinel']
                a,b=idtime(l['id']),idtime(s['id'])
                ts=lambda r:datetime.fromisoformat(r['start'].replace('Z','+00:00'))
                g1=abs((a-b).total_seconds())/60;g2=abs((ts(l)-ts(s)).total_seconds())/60
                assert day==a.date().isoformat()==b.date().isoformat() and max(g1,g2)<=45
                assert all(r['id'].split('.')[2]==tile and r['id'].endswith('.v2.0') and float(r['cloud'])<=65 for r in (l,s))
                ranked.append((float(l['cloud'])+float(s['cloud']),max(g1,g2),l['id'],s['id'],g1,g2))
            ranked.sort()
            for ix,r in enumerate(ranked):all_input.append({'area':area,'day':day,'L30':r[2],'S30':r[3],'same_day_pair_rank':ix+1})
            r=ranked[0];a,b=r[2:4];keys=(grid_key(a),grid_key(b))
            group.append(dict(area=area,day=day,L30=a,S30=b,cloud_sum=r[0],max_gap_min=r[1],id_gap_min=r[4],catalogue_gap_min=r[5],pair_variants=len(ranked),same_site_date_in_prior=bool(((old.area==area)&(old.day==day)).any()),same_scene_prior=any(k in prior for k in keys),historic_asset_hits='|'.join(sorted(set.union(set(),*[exposed.get(k,set()) for k in keys])))))
        group.sort(key=lambda r:(r['cloud_sum'],r['max_gap_min'],r['L30'],r['S30']))
        rows.extend(dict(r,rank=i) for i,r in enumerate(group,1))
    assert len(rows)==46 and len({(r['area'],r['day']) for r in rows})==46
    for band in ('L30','S30'):assert len({grid_key(r[band]) for r in rows})==46
    reg=F/'registry';reg.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(reg/'candidates.csv',index=False,encoding='utf-8')
    pd.DataFrame(all_input).to_csv(reg/'all_scene_pairs.csv',index=False)
    files=[*sorted((ROOT/'scripts').glob('hls_*.py')),*sorted((WORK/'code').glob('*.py')),WORK/'new/EXTERNAL_FREEZE.json',WORK/'new/SUPPLEMENTARY_RECRUITMENT.json',WORK/'new/RESULTS_LOCK.json',F/'candidate_source.json',reg/'candidates.csv',reg/'all_scene_pairs.csv',Path(__file__)]
    frozen={'catalogue':'All 11 and 35 dates. Process every eligible case even after the target is reached. Rank cloud sums, largest of catalogue/ID gaps, scene identifiers. No score-based stopping.',
        'eligibility':'Inherit JAG_Work/new/EXTERNAL_FREEZE.json and frozen production scripts: both clocks <=45 min, tile cloud <=65%; QA/Fmask, view zenith <=12 degrees each, difference <=6, S30 NDVI 0.45–0.90, native PAN/MSI correspondence and matched displacement, fixed receiver quadrant, 32 donors separated by >=600 m. Preserve all technical access failures separately from scientific exclusions.',
        'historical_exposure':'Exclude a repeated physical acquisition or previously scored same-site date. Audit all textual historical hits manually for actual outcome exposure. Different versions of the same tile/sensor/acquisition are one observation.',
        'methods':['HLS','A','B','G1','G2','G15','R','local_affine','median_offset','path_only','ratio_only'],
        'product':'Primary NIRv MAE B versus A. For all four bands/indices retain MAE and RMSE, HLS and strong controls. Equal quadrant within date. Equal dates, equal regions, per region/date, leave each region out; 25,000 paired resamples using original summarize.paired seed 96081. Exclude each method-specific declared registration fallback as before. Report historic 17 and additional intake separately.',
        'temporal':'Use the Figure1 temporal_changes.py two-endpoint rule: consecutive paired dates within site, positive gap, no age cap in the published operator. Its 25–160 days is the observed original range. Separately report the older frozen same-year <=60-day rule, as well as 25–160 days, excluding one-cell intervals, region-wide all-date spatial intersection and nonoverlapping adjacent edges. Register each denominator. Recheck old 12 separately if later dates split intervals. Each 90 m cell must have >=6 identical valid 30 m members, a common CRS/affine and independently issued A/B/G1/G2/HLS at both endpoints. Do not replace failures with nonadjacent pairs.',
        'interval_inference':'NDVI and NIRv computed per pixel from red,narrow-NIR at each endpoint. Average within the same 90 m cell then difference. MAE, RMSE, signed gain and win/loss versus HLS and A. Report equal interval and equal region estimands. Bootstrap entire regional sequences together (25,000 draws of regions with replacement, seed 96081), carrying shared endpoints. Conditional and coarse for few regions. Entire draws use identical intervals for both methods. Identify single-cell intervals.',
        'exclusions':['duplicate or previously scored acquisition','missing exact full-resolution inputs/access','frozen HLS QC','exact original native PAN/MSI unsupported','registration fallback','missing common held receivers/donors','incompatible grids','no qualifying shared 90 m cell','missing independently issued temporal comparator','outside duration criterion for labelled sensitivity only'],
        'four_working_days_cap':'Finish after all 46 attempted, or stop the expansion at four working days; unresolved access is not an optical rejection. No field or threshold replacement.',
        'hashes':{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    locked=reg/'PROTOCOL_FREEZE.json'
    if locked.exists():
        original=json.loads(locked.read_bytes());original.pop('registered_utc');assert original==frozen
    else:locked.write_text(json.dumps(dict(registered_utc=datetime.now(timezone.utc).isoformat(),**frozen),indent=2,ensure_ascii=False),encoding='utf-8')
    print('FROZEN',sha(locked),len(rows),'dates, historic textual hits:',[(r['area'],r['day']) for r in rows if r['historic_asset_hits']])
if __name__=='__main__':main()
