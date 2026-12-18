import json
import re
import unittest
import numpy as np
from src.coach_animation import animation_payload, render_animation_html
from src.coach_view import LOCATIONS, TACTICS, PRESSURE, make_coach_scenario
from src.models.threat import cell_centers

class AnimationTests(unittest.TestCase):
    def test_payload_all_scenarios(self):
        cells = cell_centers()
        for loc in LOCATIONS:
            for tactic in TACTICS:
                for pressure in PRESSURE:
                    s = make_coach_scenario(loc,tactic,pressure,"No wing preference")
                    d = animation_payload(s,tactic,pressure)
                    self.assertEqual(d["showDefender"],tactic != "No added pressure")
                    for i,k in enumerate(("off","def")):
                        panel = d["panels"][i]
                        self.assertAlmostEqual(sum(panel["probabilities"]),1)
                        np.testing.assert_allclose(panel["end"],s[k] @ cells,atol=1e-12)
                        self.assertAlmostEqual(panel["threat"],s[k] @ s["values"])
                        self.assertAlmostEqual(panel["near"],s["near_before" if i==0 else "near_after"])
                    if tactic=="No added pressure":
                        np.testing.assert_allclose(d["panels"][0]["end"],d["panels"][1]["end"],atol=1e-12)

    def test_html_has_safe_payload(self):
        s = make_coach_scenario("Top of the arc","Contain the drive","Moderate","No wing preference")
        evil = "</script><script>alert(1)</script>"
        doc = render_animation_html(s,evil,"Moderate")
        self.assertNotIn(evil,doc)
        self.assertNotIn("__SCENARIO_JSON__",doc)
        data=json.loads(re.search(r'<script id="scenario" type="application/json">(.*?)</script>',doc,re.S)[1])
        self.assertEqual(data["tactic"],evil)
        self.assertEqual(len(data["panels"]),2)

if __name__=="__main__":
    unittest.main()
