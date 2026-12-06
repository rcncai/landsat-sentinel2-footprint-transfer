"""Regenerate component substitutions for one disjoint set of satellite dates."""
import sys
from pathlib import Path
import numpy as np
from preregister import F,ROOT
sys.path.insert(0,str(ROOT))
from run_all import verify_table
import strong_product,substitutions,joint_test,conventional
from strong_product import OUT

def run(selected,scratch):
    original=strong_product.STORE;sub=substitutions.DEST;joint=joint_test.T;con=conventional.DEST
    targets=[scratch/n for n in ('product','substitutions','joint','conventional')]
    for path in targets:path.mkdir(parents=True,exist_ok=True)
    strong_product.STORE,substitutions.DEST,joint_test.T,conventional.DEST=targets
    try:
        for p in selected:
            name=p.stem;r=OUT/(name+'.npz')
            if not r.is_file():continue
            strong_product.process(r)
            with np.load(original/r.name) as a,np.load(strong_product.STORE/r.name) as b:
                for k in ('method','rows','cols'):np.testing.assert_array_equal(a[k],b[k])
                np.testing.assert_allclose(a['prediction'],b['prediction'],atol=1e-10,rtol=0)
            verify_table(original/(name+'_folds.csv'),strong_product.STORE/(name+'_folds.csv'))
            substitutions.evaluate(r);verify_table(sub/(name+'.csv'),substitutions.DEST/(name+'.csv'))
            joint_test.one(r);verify_table(joint/(name+'.csv'),joint_test.T/(name+'.csv'))
            conventional.evaluate(r)
            if (con/(name+'.csv')).is_file():
                verify_table(con/(name+'.csv'),conventional.DEST/(name+'.csv'))
                with np.load(con/r.name) as a,np.load(conventional.DEST/r.name) as b:
                    np.testing.assert_allclose(a['prediction'],b['prediction'],atol=1e-10,rtol=0)
    finally:strong_product.STORE,substitutions.DEST,joint_test.T,conventional.DEST=original,sub,joint,con
if __name__=='__main__':
    shard=int(sys.argv[1]);count=int(sys.argv[2])
    run(sorted(strong_product.BASE.joinpath('cases').glob('*.json'))[shard::count],Path(sys.argv[3]))
