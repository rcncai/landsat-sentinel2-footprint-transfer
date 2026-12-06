"""Reissue a disjoint shard of the external campaign and compare every saved receiver."""
import json,sys
from pathlib import Path
import numpy as np
from recover import WORK
def check(cases,folder):
    import score_external as scorer
    scorer.OUT=folder;folder.mkdir(parents=True,exist_ok=True)
    truth=WORK/'new/external_satellite/scored'
    for p in cases:
        scorer.run(p);ref=json.loads((truth/p.name).read_bytes());obs=json.loads((folder/p.name).read_bytes())
        assert obs['state']==ref['state'],(p.name,obs['state'],ref['state'])
        if ref['state']=='scored':
            with np.load(truth/(p.stem+'.npz')) as a,np.load(folder/(p.stem+'.npz')) as b:
                for key in ('rows','cols','donors'):np.testing.assert_array_equal(a[key],b[key])
                for key in ('target','prediction'):np.testing.assert_allclose(a[key],b[key],atol=1e-10,rtol=0)
if __name__=='__main__':
    cases=sorted((WORK/'new/external_satellite/cases').glob('*.json'))
    check(cases[int(sys.argv[1])::3],Path(sys.argv[2]))
