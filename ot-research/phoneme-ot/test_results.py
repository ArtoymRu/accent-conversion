"""Check the recorded panel, audio pairing, decision logic and input provenance."""
from collections import Counter
import unittest

import numpy as np

from panel import C, read, selected
from summarize import crossing, compare, METRICS, tv


class Comparison(unittest.TestCase):
    def test_first_crossing(self):
        def point(method,lam,margin,cos,phone):
            return dict(source="source",method=method,strength=lam,cosine=cos,margin=margin,
                        phone_tv=phone,wer=0.,mos=3.,formant_gap=.1)
        ref=point("identity",0,0,1,.4)
        a=[ref,point("a",.5,.1,1,.3),point("a",1,.02,1,.2)]
        b=[ref,point("b",.5,.1,.8,.35),point("b",1,.05,.7,.2)]
        self.assertAlmostEqual(crossing(a,.05)["strength"],.25)
        full,matched=compare(a,b)
        self.assertTrue(matched["used"] and matched["win"] and not full["used"])
        b[1]["margin"]=0
        b[2]["margin"]=-.1
        self.assertEqual(len(compare(a,b)),1)
        self.assertEqual(tv({"a":1},{"b":1}),1)


class Archive(unittest.TestCase):
    def test_train_only(self):
        fit=sum(C["fit"].values(),[])
        self.assertTrue(set(fit).isdisjoint(C["held"].values()))
        counts=Counter()
        for r in read("bank"):
            self.assertIn(r["speaker"],C["fit"][r["group"]])
            self.assertEqual(len(set(r["indices"].split())),int(r["count"]))
            counts[r["speaker"]]+=int(r["count"])
        self.assertEqual(len(set(counts.values())),1)
        for r in read("solvers"):
            self.assertLess(float(r["gap"]),1e-10)
            self.assertLess(float(r["mean_error"]),1e-6)
            self.assertAlmostEqual(float(r["shrink_trace"]),float(r["bary_trace"]),places=7)

    def test_grid(self):
        audio=read("audio")
        self.assertEqual(len(audio),176)
        self.assertEqual(len({r["sha256"] for r in audio}),176)
        for item in selected("test"):
            sub=[r for r in audio if r["key"]==item["key"]]
            self.assertEqual(len(sub),11)
            self.assertEqual(len(set(r["seconds"] for r in sub)),1)
            self.assertLess(abs(float(sub[0]["seconds"])-float(item["seconds"])),.025)
            self.assertTrue(all(float(r["clipped_fraction"])<.001 for r in sub))
        for rows in ("scores","ctc"):
            scored=read(rows)
            self.assertEqual(len(scored),192)
            self.assertEqual({r["id"] for r in scored if r["method"]!="raw"},{r["id"] for r in audio})
        self.assertEqual(len(read("summary")),24)
        for r in read("summary"):
            self.assertTrue(np.isfinite([float(r[k]) for k in METRICS]).all())
        self.assertEqual(sum(int(r["used"]) for r in read("comparisons")),8)

    def test_matched_local_tokens(self):
        counts=Counter((r["id"],r["index"]) for r in read("local"))
        self.assertEqual(set(counts.values()),{1})
        for r in read("phone_summary"):
            self.assertGreaterEqual(int(r["n"]),C["minimum_token_count"])
            self.assertLessEqual(float(r["target_tv"]),1.000001)
            if r["phone"] in ("AH","IH"):
                self.assertGreater(int(r["formants"]),0)


if __name__=="__main__":
    unittest.main()
