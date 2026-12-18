import unittest

import numpy as np
from panel import C, selected, read
from maps import fit, endpoints, paths, geometry


class Checks(unittest.TestCase):
    def test_bank_and_controls(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(30,5)).astype(np.float32)
        c=np.tile([-1,0,1,2,3],6)
        a={i:rng.normal(size=(15,5)) for i in [0,1]}
        b={i:y+2 for i,y in a.items()}
        mu=rng.normal(size=5)
        edits,stats=endpoints(x,c,mu,a,b,"test")
        for r in stats:
            self.assertLess(r["gap"],1e-10)
            self.assertLess(r["mean_error"],1e-7)
            self.assertAlmostEqual(r["bary_trace"],r["shrink_trace"])
        for name,lam,y in paths(x,edits):
            valid=np.isin(c,[0,1])
            np.testing.assert_array_equal(x[~valid],y[~valid])
            if name.endswith("centroid"):
                np.testing.assert_allclose(y[valid],x[valid]+2*lam,atol=1e-6)
            self.assertTrue(np.isfinite(list(geometry(y,x,c).values())).all())
        moved,_=endpoints(x+4,c,mu+4,a,b,"test")
        for name,y in moved.items():
            np.testing.assert_allclose(y,edits[name]+4,atol=1e-6)

    def test_panel(self):
        rows=selected(*C["ranges"])
        self.assertEqual(len({r["pcm_sha256"] for r in rows}),len(rows))
        for r in rows:
            self.assertEqual(r["role"] in ("test","enroll"),r["speaker"] in C["held"].values())
            self.assertEqual({v["role"] for v in rows if v["prompt"]==r["prompt"]},{r["role"]})
        self.assertEqual(len(selected("test")),16)
        self.assertEqual(sum(int(r["diagnostic"]) for r in read("coverage")),4)


if __name__=="__main__":
    unittest.main()
