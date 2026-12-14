import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from src.datasets import synthetic, SPEAKERS
from src.probing import split, evaluate
from src.transport import gaussian_map
from src.encoders import extract


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("configs/pilot.json").read_text())

    def test_map(self):
        a, b = np.random.default_rng(42).normal(size=(2, 30, 6))
        m = gaussian_map(a, b, 0.1)
        reg = 0.1 * np.eye(6)
        np.testing.assert_allclose(
            m.T @ (np.cov(a.T) + reg) @ m, np.cov(b.T) + reg, atol=1e-10
        )
        np.testing.assert_allclose(gaussian_map(a, a, 0.1), np.eye(6), atol=1e-10)

    def test_folds(self):
        ids = np.arange(24).reshape(6, 4)
        for f in range(4):
            train, test = split(ids, f)
            self.assertFalse(np.intersect1d(train, test).size)
        x = synthetic(self.cfg)
        rows = list(evaluate(x, self.cfg))
        self.assertEqual(len(rows), 72)
        self.assertEqual(rows, list(evaluate(synthetic(self.cfg), self.cfg)))
        self.assertTrue(
            all(r["displacement"] == 0 for r in rows if r["method"] == "Identity")
        )

    def test_cache(self):
        try:
            import transformers, torch
        except ImportError:
            self.skipTest("Install speech.txt")
        self.cfg["prompts"] = 2
        with TemporaryDirectory() as d:
            root = Path(d)
            for lang in self.cfg["accents"]:
                for s in SPEAKERS[lang].split():
                    folder = root / s / "wav"
                    folder.mkdir(parents=True)
                    for i in range(2):
                        p = folder / f"{i}.wav"
                        p.write_bytes(str(p).encode())
            with patch("src.encoders.load_encoder", return_value=(None, 1)), patch(
                "src.encoders.encode", return_value=np.ones((13, 5))
            ) as mock:
                args = root, self.cfg, {}, root / "cache"
                x, _ = extract(*args)
                self.assertEqual(x.shape, (2, 4, 2, 3, 5))
                extract(*args)
                self.assertEqual(mock.call_count, 16)
                p.write_bytes(b"changed")
                extract(*args)
                self.assertEqual(mock.call_count, 17)
