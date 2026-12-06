"""Verify all source-qualified candidates have reached a final state before writing prose."""
import json
from datetime import datetime,timezone
import pandas as pd
from preregister import F,WORK,ROOT,sha
from final_tables import D
from strong_product import BASE,OUT,STORE
def main():
    rec=pd.read_csv(D/'RECRUITMENT.csv')
    src=rec[rec.initial_state=='awaiting_authorized_HLS']
    assert len(src)==35
    assert not src.final_state.isin(['source_qualified','geometry_ready','need_hls_spectral','awaiting_ancillary','awaiting_green','incomplete_hls_windows']).any()
    for row in src.itertuples():
        if row.final_state=='source_error':
            assert any(s in row.reason for s in ['No independent registration support','lacks full native footprint coverage','no valid','held-out']),(row.day,row.reason)
        if row.final_state=='scored':assert (STORE/(row.area+'_'+row.day+'_timing.csv')).exists()
    old=pd.read_csv(WORK/'new/analysis/external_date_scores.csv')
    cutoff={(a,d) for a,d in zip(old.area,old.day)}
    now=rec[rec.final_state=='scored'];assert not cutoff.intersection(zip(now.area,now.day))
    allscores=pd.read_csv(D/'FINAL_DATE_RESULTS.csv');dates=allscores[allscores.method=='path_only']
    assert len(dates)==17+len(now)
    for r in dates.itertuples():
        k=r.area+'_'+r.day
        assert (F/'strong/substitutions'/(k+'.csv')).exists() and (F/'strong/end_to_end'/(k+'.csv')).exists(),k
    assert len(pd.read_csv(D/'JOINT_ENDPOINT_CHALLENGE.csv'))>0
    eligible=allscores[allscores.method=='G1']
    assert len(list((F/'strong/conventional').glob('*.csv')))==len(eligible)
    for name in ['conditions_dates.csv','compute_cost.csv','optical_field_medians.csv','additional_control_contrasts.csv']:
        assert (F/'strong'/name).exists()
    files=[*D.glob('*.csv'),*sorted((D/'interval_arrays').glob('*.npz')),*sorted((F/'strong/optics').glob('*checks.json')),
       F/'strong/SELECTION_LOCK.json',F/'strong/STRONG_PROTOCOL_FREEZE.json',F/'strong/conditions_overview.csv',F/'strong/additional_control_contrasts.csv',F/'strong/compute_cost.csv',F/'strong/parent_SFIM_contrasts.csv']
    info={'files':{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files) if p.name!='FINAL_RESULT_HASHES.csv'},'old_dates':17,'blind_dates':len(now),'combined_dates':len(dates),'sites':sorted(dates.area.unique()),'blind_sites':now.groupby('area').size().to_dict(),'satellite_inputs':496}
    path=D/'DATA_FREEZE.json'
    if path.exists():
        prior=json.loads(path.read_bytes());prior.pop('utc');assert prior==info
    else:path.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**info),indent=2))
    pd.DataFrame([dict(path=k,sha256=v,bytes=(ROOT/k).stat().st_size) for k,v in info['files'].items()]).to_csv(D/'FINAL_RESULT_HASHES.csv',index=False)
    print('Frozen',len(now),'new dates',len(dates),'total')
if __name__=='__main__':main()
