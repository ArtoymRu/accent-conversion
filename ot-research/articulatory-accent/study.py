"""Frozen panel and file conventions. Run from articulatory-accent."""
from ledger import *

def base(r):
    return P if r['key'].startswith('hindi') else OLD/'private'

def original(r):
    path=base(r)/'real'/(r['key']+'.flac')
    y,sr=sf.read(path,dtype='float32')
    assert sr==16000 and y.ndim==1 and np.isfinite(y).all()
    if 'pcm_sha256' in r: assert digest(y)==r['pcm_sha256']
    else: assert sha(path)==r['sha256']
    return y

saa=read('passages',OLD)+read('passages')
l2=[r for r in read('alignment',OLD) if r['keep']=='1']
people={r['speaker']:r for r in sorted(saa,key=lambda r:(r['sex'],GROUPS.index(r['group']))) if r['role']=='test'}
assert len(people)==10
people.update({r['speaker']:r for r in l2 if r['key'] in CFG['l2']})
assert len(people)==12
def voice(group,sex):
    x,=[s for s,r in people.items() if r.get('sex')==sex and r['group']==group]
    return x
pairs=[]
for g in CFG['primary']:
    for sex in 'FM':
        a,b=voice('English',sex),voice(g,sex)
        pairs.extend([(a,b),(b,a)])
a,b=voice('Russian','F'),voice('Spanish','F')
pairs.extend([(a,b),(b,a)])
def knots(s):
    r=people[s]
    data=np.load(base(r)/'labels'/(s+'.npz'))
    phones=[p for word in Path('stella.txt').read_text().split('|')[-1].strip().splitlines() for p in word.split()[1:]]
    x=data['a'][-len(phones):]-round(float(r['start'])*50)
    n=len(np.load(base(r)/'labels'/(r['key']+'.npy')))
    assert 0<=x[0] and x[-1]<n and min(np.diff(x))>=1
    return np.r_[-.5,x,n-.5],phones

if __name__=='__main__':
    for s,r in people.items():
        print(s,r['group'],len(original(r)),knots(s)[0][[0,1,-2,-1]] if s.islower() else 'L2')
    write('directions',[dict(voice=s,donor=t,primary=int(i<16)) for i,(s,t) in enumerate(pairs)])
