import numpy as np
import pandas as pd
from src.temporal_corruption import interventions,measure
rng=np.random.default_rng(3)
x=rng.normal(size=(16,8,768))
labels=pd.DataFrame({'speaker':np.repeat(['a','b'],8)})
b=measure(x,x,labels)
assert (b.gap_hit==1).all()
for name,a,seed,h in interventions(x):
 s=measure(h,x,labels)
 assert np.isfinite(s).all().all()
 if name in ['reverse','swaps','permutation']:
  np.testing.assert_allclose(h.mean(1),x.mean(1),atol=1e-12)
  np.testing.assert_allclose(s.variance,1,atol=1e-12)
 if name=='smoothing':np.testing.assert_allclose(s.variance,(1-a)**2,atol=1e-12)
 if name=='reverse':assert s.velocity.mean()<0
print('PASS: synthetic implementation checks only; no speech experiment')
