"""Freeze the exact selection, measured scores and strata before manuscript editing."""
import json
from datetime import datetime,timezone
from recover import WORK,ROOT,digest
if __name__=='__main__':
    new=WORK/'new'; files=[new/'EXTERNAL_FREEZE.json',new/'SUPPLEMENTARY_RECRUITMENT.json',*sorted((new/'analysis').glob('*.csv')),*sorted(new.glob('*.csv')),*sorted((new/'external_satellite/scored').glob('*')),*sorted((new/'airborne').glob('*.json'))]
    lock=new/'RESULTS_LOCK.json'; hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    if lock.exists(): assert json.loads(lock.read_bytes())['sha256']==hashes
    else: lock.write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'sha256':hashes},indent=2),encoding='utf-8')
    print(len(hashes),digest(lock))
