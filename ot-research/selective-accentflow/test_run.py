"""Lightweight archive checks, plus branch tests for the selection and decision rules."""
from collections import Counter
import unittest
import numpy as np
from panel import C,read
from summarize import decide,groupby,crossing,METRICS
from transfer import contrast,panel,paths


class Methods(unittest.TestCase):
    def test_selective_scale(self):
        rng=np.random.default_rng(105)
        x=rng.normal(size=(12,3)).astype('float32')
        c=np.array([0,0,0,1,1,1,1,1,2,2,-1,-1])
        d=np.array([[3.,1,0],[0.,4,0],[0.,0,0],[0.,0,0]])
        w=np.array([1.,0,0,0])
        g=(np.linalg.norm(d,axis=1)>0)[:,None]*d[:2].mean(0)
        z={(m,t):v for m,t,v,_ in paths(x,c,(d,w,g))}
        self.assertEqual(len(z),17)
        np.testing.assert_array_equal(z['identity',0],x)
        for v in z.values():
            np.testing.assert_array_equal(v[c>=2],x[c>=2])
            np.testing.assert_array_equal(v[c<0],x[c<0])
        for t in C['strengths']:
            v=z['selective',t]
            np.testing.assert_array_equal(v[c==1],x[c==1])
            self.assertAlmostEqual(np.linalg.norm(v-x),np.linalg.norm(z['matched',t]-x),places=5)
            np.testing.assert_allclose(v[c==0],(x[c==0]+d[0]*t),atol=1e-6)
    def test_contrasts(self):
        x=np.array([[0.,2.],[0.,1.],[0.,-1.]])
        y=x+[1.,0.]
        d,a=contrast(x,y)
        e,b=contrast(y,x)
        np.testing.assert_allclose(d,-e)
        self.assertAlmostEqual(a['score'],b['score'])
        self.assertAlmostEqual(a['pair_cos'],1.)
        self.assertTrue(0<a['loo_min']<1)
    def test_decision(self):
        def row(s,t='Spanish',win=1):
            return dict(speaker=s,target=t,informative=1,win=win,baseline='phone')
        self.assertEqual(decide([row('x'),row('x','French')]),'INCONCLUSIVE')
        self.assertEqual(decide([row('x'),row('y')]),'GO')
        self.assertEqual(decide([row('x'),row('y',win=0)]),'NO-GO')
        self.assertEqual(decide([row('x','French'),row('y','French')]),'INCONCLUSIVE')
        curve=[dict.fromkeys(METRICS,x) for x in (0,.1,.05,.2)]
        for i,p in enumerate(curve): p['strength']=i*.25
        self.assertAlmostEqual(crossing(curve,.08)['strength'],.2)
        with self.assertRaises(ValueError): crossing(curve,.3)


class Archive(unittest.TestCase):
    def test_split(self):
        for domain in C['directions']:
            rows=panel(domain)
            for key in ['speaker','prompt','text']:
                def keys(roles):return {r[key] for r in rows if r['role'] in roles}
                self.assertFalse(keys(['test','enroll'])&keys(['calibrate','fit']) if key=='speaker'
                                 else keys(['test'])&keys(['fit','enroll','calibrate']))
                if key!='speaker':
                    self.assertFalse(keys(['fit'])&keys(['enroll','calibrate']))
            if domain=='SAA':
                self.assertEqual(len(set(r['speakerid'] for r in rows)),24)
                for rows in groupby(rows,'group','role').values():
                    self.assertEqual(sum(r['sex']=='M' for r in rows),len(rows)/2)
    def test_grid(self):
        for domain,num in [('L2',153),('SAA',98)]:
            grid=read(domain+'_grid')
            ids={r['id'] for r in grid}
            self.assertEqual(len(ids),num)
            files=read(domain+'_audio')
            self.assertEqual(ids,{r['id'] for r in files})
            self.assertEqual(len(files),num)
            self.assertTrue(all(float(r['clipped_fraction'])<.001 for r in files))
            for rows in groupby(grid,'key','target').values():
                self.assertEqual(len(rows),17)
                self.assertEqual(len({r['id'] for r in rows}),17)
                for t in C['strengths']:
                    methods={r['method']:r for r in rows if float(r['strength'])==t}
                    self.assertEqual(set(methods),{'selective','matched','global','phone'})
                    self.assertAlmostEqual(float(methods['selective']['rms_step']),float(methods['matched']['rms_step']),places=5)
            for rows in groupby(read(domain+'_weights'),'source','target').values():
                self.assertEqual(sum(int(r['weight']) for r in rows),sum(float(r['score'])>0 for r in rows[:(len(rows)+2)//3]))
    def test_totals(self):
        for d in C['directions']:
            obs=read(d+'_scores')
            self.assertEqual(len(obs),len({r['id'] for r in obs}))
            raw={r['key']+'_raw' for r in panel(d) if r['role']=='test'}
            self.assertEqual({r['id'] for r in obs},raw|{r['id'] for r in read(d+'_audio')})
            self.assertTrue(all(abs(float(r['wer'])-int(r['errors'])/int(r['words']))<1e-8 for r in obs))
        self.assertEqual(len(read('summary')),9*17)
        self.assertEqual(len(read('comparisons')),9*3)


if __name__=='__main__': unittest.main()
