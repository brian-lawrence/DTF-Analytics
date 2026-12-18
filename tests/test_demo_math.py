import unittest
import numpy as np
from src.demo_math import scenario

class DemoTests(unittest.TestCase):
    def test_normalized(self):
        for x in [-40,0,40]:
            for y in [-22,0,22]:
                for steering in [-1,1]:
                    s=scenario(x,y,25,steering,1,.7)
                    for p in [s["off"],s["def"]]:
                        self.assertEqual(p.shape,(50,))
                        self.assertTrue(np.isfinite(p).all())
                        self.assertTrue((p>=0).all())
                        self.assertAlmostEqual(p.sum(),1)
                    self.assertTrue((s["personal_values"]>=0).all())
                    self.assertAlmostEqual(((s["off"]-s["def"])*s["values"]).sum(),s["funneling"]["dtf"])
    def test_zero_pressure(self):
        s=scenario(-10,2,10,1,0,.5)
        np.testing.assert_allclose(s["off"],s["def"])
        self.assertAlmostEqual(s["personalization"]["pdtf"],0)
    def test_zero_preference(self):
        s=scenario(-10,2,10,1,1,0)
        self.assertAlmostEqual(s["personalization"]["psa"],0)
    def test_invalid_input(self):
        with self.assertRaises(ValueError): scenario(-10,0,10,0,2)

if __name__=="__main__":unittest.main()
