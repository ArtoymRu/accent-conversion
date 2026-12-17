import json
import tempfile
import unittest
from hashlib import sha256

import numpy as np

from sampled.run import GRID, audit, categorical, trial


class Sampling(unittest.TestCase):
    def test_bins(self):
        p = [0, .75, 0, .25] + [0]*6
        for u, expected in [(0, 1), (3*GRID//4-1, 1), (3*GRID//4, 3), (GRID-1, 3)]:
            self.assertEqual(categorical(p, u), expected)
        with self.assertRaises(AssertionError):
            categorical(p, GRID)

    def test_sequence_and_replay(self):
        for flag in (0, 1):
            events = []
            with tempfile.TemporaryFile('w+') as f:
                def target(n):
                    self.assertEqual(n, 10)
                    f.seek(0)
                    a, c = f.readlines()
                    self.assertEqual(json.loads(c)[0], sha256(a.encode()).hexdigest())
                    events.append('target')
                    return 8

                def run(x):
                    events.append('pass')
                    self.assertIn('assistant\n3<|im_end|>', x)
                    self.assertIn('target was 8' if flag else 'Trial recorded.', x)
                    return np.zeros(2)

                trial(0, f, lambda i: [.75, 0, 0, .25]+[0]*6, run,
                      lambda k: events.append(k) or GRID-1, target,
                      lambda k: events.append(k) or flag)
                self.assertEqual(events, [53, 'target', 2, 'pass'])
                f.seek(0)
                lines = f.readlines()
                self.assertEqual(audit(lines, 1)[0, 0], 3)
                with self.assertRaises(AssertionError):
                    audit(lines[:-1], 1)
                row = json.loads(lines[0])
                row[3] = 0
                lines[0] = json.dumps(row)+'\n'
                with self.assertRaises(AssertionError):
                    audit(lines, 1)
                lines[1] = json.dumps([sha256(lines[0].encode()).hexdigest(),
                                       json.loads(lines[1])[1]])
                with self.assertRaises(AssertionError):
                    audit(lines, 1)
