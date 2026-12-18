"""Numerical unit checks and integrity checks for the archived experiment."""
import unittest

import numpy as np

from common import C, read
from transport import describe, fit, paths, trace


class Maps(unittest.TestCase):
    def test_singular(self):
        rng = np.random.default_rng(100)
        x, y = rng.normal(size=(2, 8, 16))
        maps, d = fit(x, y)
        self.assertLess(d["covariance_error"], 1e-9)
        self.assertLess(d["marginal_error"], C["marginal_tolerance"])
        np.testing.assert_allclose(maps["entropic"](x).mean(0), y.mean(0), atol=1e-8)
        self.assertAlmostEqual(trace(maps["shrinkage"](x)), trace(maps["entropic"](x)))
        self.assertLessEqual(trace(maps["entropic"](x)), trace(y))
        self.assertAlmostEqual(trace(maps["centroid"](x)), trace(x))
        for name, strength, z in paths(maps, x):
            np.testing.assert_allclose(z, x + strength*(maps[name](x)-x), atol=1e-13)

    def test_wasserstein(self):
        x = np.eye(4)
        self.assertAlmostEqual(describe(x, x, x+3)["w2"], 6)
        self.assertAlmostEqual(describe(x, x, x*2)["shape_gap"], np.sqrt(trace(x)))
        self.assertAlmostEqual(describe(x, x, x)["effective_rank"], 3)


class Archived(unittest.TestCase):
    def test_disjoint(self):
        panel = read("panel.csv")
        held = {g["held"] for g in C["groups"].values()}
        self.assertEqual(len(set(r["pcm_sha256"] for r in panel)), 250)
        self.assertTrue(all((r["speaker"] in held) == (r["role"] != "fit") for r in panel))
        for role, count in C["prompt_counts"].items():
            prompts = {r["prompt"] for r in panel if r["role"] == role}
            self.assertEqual(len(prompts), count)
            self.assertFalse(prompts & {r["prompt"] for r in panel if r["role"] != role})

    def test_controls(self):
        audio = read("audio.csv")
        scores = read("scores.csv")
        self.assertEqual(len(audio), 90)
        self.assertEqual(len({r["wav_sha256"] for r in audio}), 90)
        self.assertEqual([r["id"] for r in audio], [r["id"] for r in scores])
        projected = {(r["speaker"], r["index"], r["method"], r["strength"]):r["sha256"]
                     for r in read("projection.csv")}
        for r in audio:
            self.assertEqual(r["hooks"], "5")
            self.assertEqual(r["injection_sha256"], projected[r["speaker"], r["text_id"], r["method"], r["strength"]])
        for g in C["groups"].values():
            for i in range(len(C["texts"])):
                rows = [r for r in audio if r["speaker"] == g["held"] and int(r["text_id"]) == i]
                self.assertEqual(len(rows), 9)
                for field in ("prefix_sha256", "latent_sha256", "seed", "seconds"):
                    self.assertEqual(len(set(r[field] for r in rows)), 1)
                self.assertEqual(len(set(r["injection_sha256"] for r in rows)), 9)
        for r in scores:
            self.assertTrue(np.isfinite([float(r[k]) for k in ("target_margin","speaker_cos","utmos","wer")]).all())


if __name__ == "__main__":
    unittest.main()
