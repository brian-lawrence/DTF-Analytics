import unittest
import numpy as np
from src.coach_view import (LOCATIONS,TACTICS,PRESSURE,PREFERENCES,
                            make_coach_scenario,probability_columns)

class CoachViewTests(unittest.TestCase):
    def test_all_preset_choices(self):
        for loc in LOCATIONS:
            for tactic in TACTICS:
                for pressure in PRESSURE:
                    for pref in PREFERENCES:
                        s=make_coach_scenario(loc,tactic,pressure,pref)
                        self.assertAlmostEqual(s['off'].sum(),1)
                        self.assertAlmostEqual(s['def'].sum(),1)
                        self.assertTrue(np.isfinite(s['relative_change']))
                        self.assertTrue(0 <= s['near_before'] <= 1+1e-8)
                        self.assertTrue(0 <= s['near_after'] <= 1+1e-8)
                        if tactic=='No added pressure':
                            self.assertAlmostEqual(s['funneling']['dtf'],0)
                            self.assertAlmostEqual(s['near_after'],s['near_before'])
                        if pref=='No wing preference':
                            self.assertAlmostEqual(s['personalization']['psa'],0)
    def test_mesh_heights(self):
        p=np.arange(1,51,dtype=float); p/=p.sum()
        v,t,val=probability_columns(p)
        self.assertEqual(v.shape,(400,3)); self.assertEqual(t.shape,(600,3))
        self.assertTrue((t>=0).all() and (t<len(v)).all())
        np.testing.assert_allclose(v[:,2].reshape(50,8)[:,4:],np.repeat((100*p)[:,None],4,axis=1))
        np.testing.assert_allclose(val.reshape(50,8)[:,0],100*p)
    def test_invalid_mesh_input(self):
        with self.assertRaises(ValueError): probability_columns(np.ones(50))

if __name__=='__main__': unittest.main()
