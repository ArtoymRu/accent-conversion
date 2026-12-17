import unittest,tempfile
from collect import *
from analyze import audit,delta,power

class Study(unittest.TestCase):
    def test_order(self):
        with tempfile.TemporaryFile('w+') as f:
            events=[]
            def draw(n):
                f.seek(0)
                self.assertEqual(len(f.readlines()),2)
                events.append(n)
                return n-1
            def run(x):
                self.assertEqual(events,[10,2])
                self.assertIn('target was 9',x)
                events.append(x)
                return np.zeros(1)
            trial(0,f,lambda i:[.1]*10,run,draw)
            self.assertEqual(len(events),3)
            f.seek(0)
            lines=f.readlines()
            audit(lines,1)
            lines[0]+=' '
            with self.assertRaises(AssertionError):
                audit(lines,1)
            with self.assertRaises(AssertionError):
                audit(lines[:-1],1)

    def test_neutral(self):
        self.assertEqual(len({follow(4,t,0) for t in range(10)}),1)

    def test_stats(self):
        self.assertEqual(delta(np.array([0,1]),np.array([False,True])),1)
        self.assertAlmostEqual(power(1000,0),.05,4)
