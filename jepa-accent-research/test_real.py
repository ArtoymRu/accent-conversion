import unittest
import numpy as np
import pandas as pd
from src.real import panel, mfcc
from src.mappings import maps, scores
from src.study import folds
from src.representation import verify


class RealData(unittest.TestCase):
    def test_panel(self):
        df = panel("scale")
        self.assertEqual(len(df), 24 * 87)
        self.assertEqual(df.sha256.nunique(), len(df))
        self.assertEqual(df.groupby("prompt").transcript.nunique().max(), 1)
        self.assertEqual(df.groupby("speaker").size().min(), 87)
        self.assertEqual(len(panel("pilot")), 128)

    def test_train_only(self):
        df = panel("pilot")
        x = np.random.default_rng(7).normal(size=(128, 1, 20))
        k, a, b, z, clf = next(folds(df, x, 0, True))
        self.assertFalse(set(df.prompt[a]) & set(df.prompt[b]))
        self.assertFalse(set(df.speaker[a]) & set(df.speaker[b]))
        x[b] += 500
        _, _, _, z2, clf2 = next(folds(df, x, 0, True))
        np.testing.assert_allclose(z[a], z2[a])
        np.testing.assert_allclose(clf.coef_, clf2.coef_)

    def test_mappings(self):
        a, b, u = np.random.default_rng(42).normal(size=(3, 48, 12))
        first, w2, _, err = maps(a, b, u)
        self.assertLess(err, 1e-9)
        self.assertGreater(w2, 0)
        for name, m in first.items():
            np.testing.assert_allclose(m[:2], maps(a, b, u[:2])[0][name], atol=1e-12)
        identity, _, _, _ = maps(a, a, u)
        np.testing.assert_allclose(identity["Gaussian OT"], u, atol=1e-10)
        np.testing.assert_allclose(
            first["Centroid"], u + b.mean(0) - a.mean(0), atol=1e-10
        )

    def test_verification(self):
        y = np.repeat(np.arange(3), 6)
        self.assertEqual(verify(np.eye(3)[y], y, np.tile(np.arange(6), 3))["eer"], 0.0)
        self.assertEqual(mfcc(np.ones(16000)).shape, (1, 49, 13))
