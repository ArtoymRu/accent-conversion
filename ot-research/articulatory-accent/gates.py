"""Apply PLAN.md without pooling L2 or treating directions as speakers."""
import sys
from study import *

def scores():
    return {r['id']:r for r in read('scores')}

def mean(rows,key):
    return float(np.mean([float(r[key]) for r in rows]))

def validation():
    refs=np.load(P/'refs.npz')
    def margin(uid,g,h):
        return float(np.load(P/(uid+'.accent.npy'))@(refs[g]-refs[h]))
    results=[]
    valid=set()
    for g,h in [('English',g) for g in CFG['primary']]+[('Russian','Spanish')]:
        rows=[]
        for a,b in [(g,h),(h,g)]:
            for sex in 'FM':
                s=voice(a,sex)
                rows.append(dict(pair=g+'-'+h,speaker=s,group=a,real=margin(s+'_real',a,b)))
        ok=all(x['real']>0 for x in rows)
        if ok: valid.update([(g,h),(h,g)])
        for r in rows:
            a=r['group']
            r.update(valid=int(ok),identity=margin(r['speaker']+'_identity',a,h if a==g else g) if ok else '')
        results+=rows
    write('validation',results)
    return valid,margin,results

def stage_a():
    data=scores()
    assert all(s+'_identity' in data for s in people)
    valid,_,checks=validation()
    real,rec=[[data[s+'_'+m] for s in people if s.islower()] for m in ['real','identity']]
    limits=CFG['a']
    ok=(mean(rec,'wer')<=limits['max_wer'] and mean(rec,'wer')-mean(real,'wer')<=limits['max_increase']
        and mean(rec,'voice')>=limits['min_voice'] and mean(real,'mos')-mean(rec,'mos')<=limits['max_mos_drop'])
    for g,h in sorted(valid):
        group=[r for r in checks if r['group']==g and h in r['pair'].split('-')]
        assert len(group)==2
        print(g,h,'original / identity own-L1 margin',mean(group,'real'),mean(group,'identity'))
        ok &= mean(group,'identity')>0
    for subset in [real,rec]:
        print(subset[0]['mode'],{k:mean(subset,k) for k in ['wer','voice','mos']})
    print('A pass',ok)
    return ok

def stage_b():
    data=scores()
    valid,margin,_=validation()
    rows=[]
    for i,(s,t) in enumerate(pairs):
        r=data[f'{s}_{t}_swap']
        a,b=people[s]['group'],people[t]['group']
        adv=float(r['voice'])-float(r['other_voice'])
        limits=CFG['b']
        ok=(float(r['wer'])<=limits['max_wer'] and float(r['voice'])>=limits['min_voice']
            and adv>limits['min_advantage'])
        rows.append(dict(voice=s,donor=t,primary=int(i<16),wer=r['wer'],source_cos=r['voice'],
            donor_cos=r['other_voice'],advantage=adv,passed=int(ok),
            target_margin=margin(r['id'],b,a) if (a,b) in valid else ''))
    write('swaps',rows)
    passed=[(r['voice'],r['donor']) for r in rows if r['passed']]
    primary=[p for p in passed if p in pairs[:16]]
    reciprocal=sum((t,s) in primary for s,t in primary)//2
    print('B primary passes',len(primary),'of 16, reciprocal pairs',reciprocal,'total passes',len(passed))
    return passed if len(primary)>=8 else []

if __name__=='__main__':
    if not stage_a(): sys.exit(2)
    if sys.argv[1]=='B' and not stage_b(): sys.exit(3)
