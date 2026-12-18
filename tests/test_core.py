import unittest
import numpy as np
import pandas as pd
from src.metrics.core import funneling, personalization, disruption, sqs, cluster_ci
from src.models.threat import coordinates_to_cells, cell_centers, solve_threat
from src.data import normalize_ids, pair_probabilities,PROB_COLS

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.p=np.eye(50)[0];self.q=np.eye(50)[49]; self.v=np.linspace(1,.1,50)
    def test_grid(self):
        c=cell_centers()
        np.testing.assert_array_equal(coordinates_to_cells(c[:,0],c[:,1]),np.arange(50))
    def test_funneling(self):
        z=funneling(self.p,self.q,self.v,49)
        self.assertAlmostEqual(z["dtf"],.9)
        self.assertAlmostEqual(z["dtf"],z["ots"]-z["rts"])
    def test_personal(self):
        z=personalization(self.p,self.q,self.v,self.v*2)
        self.assertAlmostEqual(z["psa"],.9)
    def test_disruption(self):
        z=disruption([.5,.2,.2,.05,.05],[.4,.2,.2,.15,.05])
        self.assertAlmostEqual(z["cps"],.1);self.assertAlmostEqual(z["tpu"],.1)
        self.assertAlmostEqual(z["ads"],.1)
    def test_bad_probability(self):
        with self.assertRaises(ValueError): funneling(self.p*2,self.q,self.v)
    def test_bellman(self):
        p=.5*np.eye(50);r=np.ones(50)*.2
        np.testing.assert_allclose(solve_threat(p,r),.4)
    def test_sqs(self):
        self.assertAlmostEqual(float(sqs(1.1,.9)),.2)
    def test_ci(self):
        d=pd.DataFrame({"game_id":["1","1","2"],"metric":[1.,1.,3.]})
        lo,hi=cluster_ci(d,"metric")
        self.assertLessEqual(lo,1.01);self.assertGreaterEqual(hi,2.99)
    def test_pairs(self):
        rows=[]
        for tag,p in [("offensive",self.p),("defense_aware",self.q)]:
            rows.append(dict(game_id=1,frame_idx=55,model="logistic",feature_set=tag,fold=2,destination_cell=49,**dict(zip(PROB_COLS,p))))
        po,pd_,fold=pair_probabilities(normalize_ids(pd.DataFrame(rows)),"1",55,"logistic")
        self.assertEqual(fold,2);np.testing.assert_equal(po,self.p);np.testing.assert_equal(pd_,self.q)

if __name__=="__main__":unittest.main()
