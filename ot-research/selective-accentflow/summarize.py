"""Paired descriptive support analysis, one speaker at a time."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from panel import C,read,save,T

METRICS=('margin','voice','mos','wer','rms_step','drift','strength')
METHODS=('global','phone','selective','matched')


def mean(rows,key):
    return float(np.mean([float(r[key]) for r in rows]))


def groupby(rows,*fields):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    return groups


def interp(a,b,t):
    return {k:a[k]+(b[k]-a[k])*t for k in METRICS}


def crossing(curve,value):
    for a,b in zip(curve,curve[1:]):
        if a['margin']<=value<=b['margin'] and a['margin']<b['margin']:
            return interp(a,b,(value-a['margin'])/(b['margin']-a['margin']))
    raise ValueError('outside observed support')


def comparison(lines,test,baseline,valid):
    a,b=lines[test],lines[baseline]
    start=a[0]['margin']
    gain=(min(max(r['margin'] for r in curve) for curve in (a,b))-start)/2
    out=dict(method=test,baseline=baseline,screen=int(valid),common_gain=gain,
             informative=int(valid and gain>=.01),strength='',base_strength='',
             delta_voice='',delta_mos='',delta_wer='',margin_over_matched='',win=0)
    if gain>0:
        x,y=[crossing(z,start+gain) for z in [a,b]]
        control=lines['matched']
        i=next(i for i in range(1,len(control)) if x['strength']<=control[i]['strength']+1e-10)
        w=interp(control[i-1],control[i],(x['strength']-control[i-1]['strength'])/.25)
        out.update(strength=x['strength'],base_strength=y['strength'],margin_over_matched=x['margin']-w['margin'],
                   **{'delta_'+k:x[k]-y[k] for k in ('voice','mos','wer')})
        out['win']=int(out['informative'] and out['delta_voice']>=.01 and out['delta_mos']>=.05 and
                       out['delta_wer']<=.03 and out['margin_over_matched']>=0)
    return out


def decide(rows):
    primary=[r for r in rows if r['informative'] and r['baseline']=='phone']
    votes=groupby(primary,'speaker')
    wins=sum(mean(sub,'win')>.5 for sub in votes.values())
    spanish=[r for r in primary if r['target']=='Spanish']
    if len(votes)<2 or not spanish: return 'INCONCLUSIVE'
    return 'GO' if wins>=2 and wins>len(votes)/2 and any(r['win'] for r in spanish) else 'NO-GO'


def main():
    summaries,checks,pairs,flags,repro=[],[],[],[],[]
    for d in C['directions']:
        scores={r['id']:r for r in read(d+'_scores')}
        flags.extend({k:r[k] for k in ('id','reference','hypothesis','errors','words','wer','repeated')}
                     for r in scores.values() if float(r['wer'])>=.5 or int(r['repeated']))
        raw=[r for r in scores.values() if r['id'].endswith('_raw')]
        for (src,tgt,sp),grid in groupby(read(d+'_grid'),'source','target','speaker').items():
            def margin(r): return float(r[tgt])-float(r[src])
            meta=dict(domain=d,source=src,target=tgt,speaker=sp)
            real=[margin(r) for r in raw if r['speaker']==sp]
            targets=[margin(r) for r in raw if r['group']==tgt]
            identity=[margin(scores[r['id']]) for r in grid if r['method']=='identity']
            ok=np.mean(real)<0 and np.mean(targets)>0 and np.mean(identity)<0
            checks.append(dict(**meta,source_margin=np.mean(real),target_margin=np.mean(targets),
                               identity_margin=np.mean(identity),source_hits=sum(m<0 for m in real),
                               source_total=len(real),target_hits=sum(m>0 for m in targets),
                               target_total=len(targets),valid=int(ok)))
            local=[]
            for (method,lam),part in groupby(grid,'method','strength').items():
                obs=[scores[r['id']] for r in part]
                n,e=[sum(int(r[k]) for r in obs) for k in ('words','errors')]
                local.append(dict(**meta,method=method,strength=float(lam),clips=len(obs),
                                  words=n,errors=e,wer=e/n,voice=mean(obs,'voice'),mos=mean(obs,'mos'),
                                  margin=np.mean([margin(r) for r in obs]),gain=np.mean([margin(r) for r in obs])-np.mean(identity),
                                  **{k:mean(part,k) for k in ('mean_step','rms_step','drift')}))
            summaries.extend(local)
            lines={m:sorted([r for r in local if r['method'] in ['identity',m]],key=lambda r:r['strength'])
                   for m in METHODS}
            for other in ('phone','matched','global'):
                pairs.append(dict(**meta,**comparison(lines,'selective',other,ok)))
        for (src,tgt,weight),rows in groupby(read(d+'_weights'),'source','target','weight').items():
            repro.append(dict(domain=d,source=src,target=tgt,selected=weight,phones=len(rows),
                              **{k:mean(rows,k) for k in ('loo_min','loo_mean','ratio','pair_cos')},
                              positive=sum(float(r['pair_cos'])>0 for r in rows)))
    for name,rows in [('summary',summaries),('screen',checks),('comparisons',pairs),('stability',repro)]:
        save(name,rows)
    with (T/'extreme.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','reference','hypothesis','errors','words','wer','repeated'],lineterminator='\n')
        writer.writeheader()
        writer.writerows(flags)
    print('Extreme or repeated',len(flags),'decision',decide(pairs))
    for row in pairs:
        if row['baseline']=='phone': print(row['speaker'],row['target'],row['screen'],row['common_gain'],row['win'])

if __name__=='__main__': main()
