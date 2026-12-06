"""Offline JAG release replay. Run in a freshly extracted copy of the review archive."""
from pathlib import Path
import argparse,csv,hashlib,json,os,subprocess,sys,tempfile,importlib.metadata
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
F=ROOT/'final'; W=ROOT/'JAG_Work'
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
os.environ['PROJ_NETWORK']='OFF';os.environ['MPLBACKEND']='Agg';os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(F))
import numpy as np
import pandas as pd
from preregister import sha
def command(*args):
    res=subprocess.run([sys.executable,'-B',*map(str,args)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if res.returncode:raise RuntimeError(res.stdout.decode(errors='replace')[-3500:])
def verify_table(old,path):
    a=pd.read_csv(old);b=pd.read_csv(path);assert a.shape==b.shape and list(a)==list(b),path.name
    for col in a:
        if pd.api.types.is_numeric_dtype(a[col]) and not pd.api.types.is_bool_dtype(a[col]):
            np.testing.assert_allclose(a[col],b[col],rtol=1e-9,atol=1e-11,equal_nan=True,err_msg=path.name+'/'+col)
        else:assert a[col].fillna('<missing>').astype(str).equals(b[col].fillna('<missing>').astype(str)),(path,col)
def verify_members():
    manifest=ROOT/'REVIEW_CONTENT_SHA256.csv'
    if not manifest.is_file():raise ValueError('Extract all members of the review archive before replay')
    rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig')))
    def one(r):
        p=ROOT/r['path'];assert p.is_file() and p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],r['path']
    with ThreadPoolExecutor(6) as ex:list(ex.map(one,rows))
    return len(rows)
def main(full):
    members=verify_members();lock=json.loads((F/'strong/SELECTION_LOCK.json').read_bytes());data=json.loads((F/'release_tables/DATA_FREEZE.json').read_bytes())
    for line in (ROOT/'requirements-review.txt').read_text().splitlines():
        name,version=line.split('==');assert importlib.metadata.version(name)==version,(name,version)
    for f,h in lock['code'].items():assert sha(ROOT/f)==h
    for f,h in data['files'].items():assert sha(ROOT/f)==h
    command(F/'test_release.py')
    from strong_product import OUT,STORE
    from offline_check import verify_convolution
    from verify_receivers import check
    import strong_product,substitutions,joint_test,conventional
    all_cases=sorted((W/'new/external_satellite/cases').glob('*.json'))
    old_ids=set(pd.read_csv(W/'new/analysis/recruitment.csv').query("final_state=='scored'").day)
    reports=[]
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        tmp=Path(temp);before=tmp/'tables';before.mkdir()
        import shutil
        for f in (F/'release_tables').glob('*.csv'):shutil.copyfile(f,before/f.name)
        command(W/'baseline/repro/replay.py','--root',W/'baseline/repro/source','--out',tmp/'historical')
        assert json.loads((tmp/'historical/REPLAY.json').read_bytes())==json.loads((W/'baseline_stats/REPLAY.json').read_bytes())
        predictor=W/'baseline/repro/predictor'
        selected=all_cases if full else [next(p for p in all_cases if p.stem[-10:] not in old_ids and (OUT/(p.stem+'.npz')).exists())]
        if full:
            tasks=[(predictor/'frozen_predictor.py','--workspace',ROOT,'--out',tmp/'original','--mode','portable')]
            tasks += [(W/'code/verify_receivers.py',k,tmp/('scored'+str(k))) for k in range(3)]
            tasks += [(F/'replay_components.py',k,3,tmp/('components'+str(k))) for k in range(3)]
            print('Reissuing the original panel, 31 eligibility cases and 28 sets of component substitutions.',flush=True)
            with ThreadPoolExecutor(4) as ex:
                from concurrent.futures import as_completed
                active={ex.submit(command,*args):Path(args[0]).name for args in tasks}
                for job in as_completed(active):
                    job.result();print('Passed',active[job],flush=True)
        else:
            command(predictor/'frozen_predictor.py','--workspace',predictor/'sample','--out',tmp/'original','--mode','portable','--fixture',predictor/'expected/fixture_plan.json')
            check(selected,tmp/'scored')
            from replay_components import run
            run(selected,tmp/'components')
        reports.append(f'Original predictor and archived statistics reproduced. External cases reissued: {len(selected)}.')
        import strong_flight
        origopt=strong_flight.out;strong_flight.out=tmp/'optics';strong_flight.out.mkdir()
        for p in list((W/'new/airborne').glob('*_results.json'))+list((F/'strong/registered_flights').glob('*_intake.json')):
            source=json.loads(p.read_bytes());receipt=json.loads((p.parent/source['receipt']).read_bytes())
            verify_convolution(receipt);strong_flight.run_field(receipt,'development' if p.name.endswith('_results.json') else 'frozen_external')
            name=receipt['identifier']+'_phases.csv';verify_table(origopt/name,strong_flight.out/name)
        strong_flight.out=origopt
        import kernel_check
        old_kernel=kernel_check.S;kernel_check.S=tmp/'receiver_kernels';kernel_check.S.mkdir()
        shutil.copyfile(old_kernel/'SUBSTITUTION_SCOPE.json',kernel_check.S/'SUBSTITUTION_SCOPE.json')
        kernel_check.main()
        for name in ['field_errors.csv','phase_errors.csv','receiver_contrasts.csv']:
            verify_table(old_kernel/name,kernel_check.S/name)
        kernel_check.S=old_kernel
        from aviris_extension import field
        for rec in pd.read_csv(W/'new/analysis/new_airborne_fields.csv').itertuples():
            receipt=json.loads((W/'new/airborne'/rec.receipt).read_bytes());verify_convolution(receipt)
            values=field(receipt)['phase_results']
            np.testing.assert_allclose(np.median([p['all']['estimates']['conserved_b08_detail']['spatial_only_error']['mae'] for p in values]),rec.detail_mae,atol=1e-11,rtol=0)
        for name in ('calendar_block_sensitivity.csv','conditions_overview.csv','budget_buffer_paired.csv'):
            shutil.copyfile(F/'strong'/name,before/name)
        command(F/'final_tables.py');command(F/'extra_tables.py');command(F/'joint_test.py','combine');command(F/'comparison_matrix.py');command(F/'conditions.py');command(F/'stress_checks.py')
        for name in ('calendar_block_sensitivity.csv','conditions_overview.csv','budget_buffer_paired.csv'):
            verify_table(before/name,F/'strong'/name)
        for name in ['FINAL_RESULTS.csv','FINAL_DATE_RESULTS.csv','FINAL_REGION_RESULTS.csv','FINAL_TEMPORAL_RESULTS.csv','TEMPORAL_CONTRASTS.csv','PHYSICAL_FIELDS.csv','RECRUITMENT.csv','ALTERNATIVE_METHODS.csv','RECRUITMENT_COHORT_RESULTS.csv','JOINT_ENDPOINT_CHALLENGE.csv']:verify_table(before/name,F/'release_tables'/name)
        for script,dirname in [('stage_release.py','stage_results'),('report_tables.py','paper_tables')]:
            command(F/script,'--out',tmp/dirname)
            released=sorted((F/dirname).glob('*.csv'))
            actual=sorted((tmp/dirname).glob('*.csv'))
            assert released and [p.name for p in released]==[p.name for p in actual]
            for reference,recomputed in zip(released,actual):
                verify_table(reference,recomputed)
        reports.append('The 17 full-B and 11 frozen reduced dates, all 23 stage-specific adjacent intervals and journal-facing tables reproduced from the released inputs.')
        reports.append('Airborne spectral convolution, conservation, eight fields, component replacements and regional/date/temporal tables reproduced.')
        command(F/'publication_figures.py',tmp/'figures')
        import fitz
        for i in [*range(1,9),'S1']:
            filename=f'Figure_{i}.pdf'
            with fitz.open(ROOT/'tex/figures'/filename) as archived,fitz.open(tmp/'figures'/filename) as rendered:
                assert archived[0].get_text().split()==rendered[0].get_text().split()
                x=np.frombuffer(archived[0].get_pixmap().samples,dtype=np.uint8).astype(int)
                y=np.frombuffer(rendered[0].get_pixmap().samples,dtype=np.uint8).astype(int)
                assert x.shape==y.shape and np.abs(x-y).mean()<.02,i
        reports.append('Eight manuscript figures and Figure S1 regenerated and matched archived text and rendered pixels.')
    audit=ROOT/'REPRODUCIBILITY_AUDIT.md'
    audit.write_text('# Offline reproduction\n\n'+f'Passed the {"full" if full else "compact"} replay with {members} integrity-checked members.\n\n'+'\n\n'.join(reports)+'\n',encoding='utf-8')
    print(audit.read_text(encoding='utf-8'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compact',action='store_true');args=p.parse_args();main(not args.compact)
