"""Numerical unit and integration checks for the specific claims in this release."""
import json
import unittest
import numpy as np
import pandas as pd
from preregister import F,WORK
from strong_product import STORE,OUT
from strong_flight import parent_mean,lift

class ReleaseChecks(unittest.TestCase):
    def test_cut_and_complete_parents(self):
        narrow=np.array([[.30]]);wide=np.array([[.1,.2],[.3,.4]])
        value=lift(narrow)*wide/lift(parent_mean(wide))
        np.testing.assert_allclose(parent_mean(value),narrow,atol=1e-15)
        self.assertNotAlmostEqual(value[:,0].mean(),value[:,1].mean())
        np.testing.assert_allclose(value,lift(narrow)*(wide/lift(parent_mean(wide))),atol=1e-15)

    def test_all_measured_conservation(self):
        files=list((F/'strong/optics').glob('*checks.json'));self.assertEqual(len(files),8)
        for p in files:
            evidence=json.loads(p.read_bytes());self.assertEqual(len(evidence['phases']),16)
            self.assertLessEqual(max(evidence['checks'].values()),1e-6)
            self.assertTrue(all(x['common_pixels']>0 for x in evidence['phases']))

    def test_matched_receivers_and_spatial_exclusion(self):
        for p in STORE.glob('*.npz'):
            with np.load(p) as val,np.load(OUT/p.name) as ref:
                for k in ('rows','cols'):np.testing.assert_array_equal(val[k],ref[k])
                self.assertTrue(np.isfinite(val['prediction']).all())
                donors=np.unique(ref['donors'],axis=0)
                for q in np.unique(donors[:,0]):
                    d=donors[donors[:,0]==q,1:];self.assertEqual(len(d),32)
                    r0,c0=80*(int(q)//2),80*(int(q)%2)
                    dy=np.maximum.reduce([r0-d[:,0],d[:,0]-r0-79,np.zeros(len(d))])
                    dx=np.maximum.reduce([c0-d[:,1],d[:,1]-c0-79,np.zeros(len(d))])
                    self.assertGreaterEqual(np.min(np.hypot(dy,dx))*30,600)

    def test_primary_comparisons_and_holdouts(self):
        d=F/'release_tables';date=pd.read_csv(d/'FINAL_DATE_RESULTS.csv')
        w=date[date.method=='path_only'];self.assertEqual(len(w),28);self.assertEqual(w.area.nunique(),5)
        hold=w[w.cohort=='frozen_external'];self.assertEqual(len(hold),11)
        previous=pd.read_csv(WORK/'new/analysis/external_date_scores.csv')
        self.assertFalse(set(zip(hold.area,hold.day))&set(zip(previous.area,previous.day)))
        totals=pd.read_csv(d/'FINAL_RESULTS.csv')
        for _,r in totals.iterrows():
            records=date if r.cohort=='combined' else date[date.cohort==r.cohort]
            tab=records.pivot(index=['area','day'],columns='method',values='nirv_mae')[[r.tested,r.control]].dropna()
            gain=tab[r.control]-tab[r.tested]
            self.assertEqual(len(tab),r.dates)
            self.assertAlmostEqual(100*gain.mean()/tab[r.control].mean(),r.date_percent,places=9)
            self.assertAlmostEqual(gain.groupby(level=0).mean().mean(),r.gain,places=12)
        joint=pd.read_csv(d/'JOINT_ENDPOINT_CHALLENGE.csv')
        sfim=joint[joint.product_control=='parent_SFIM_transfer']
        self.assertLess(sfim.max_abs_satellite_band_difference.max(),2.3e-16)
        self.assertFalse(sfim.both_practical_gates_pass.any())

if __name__=='__main__':unittest.main()
