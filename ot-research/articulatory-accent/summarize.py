"""Replay paired estimates and the stopping decision using the published tables alone."""
from ledger import *

people={r['speaker']:r for r in read('panel')}

def avg(rows,k):
    return float(np.mean([float(r[k]) for r in rows]))

def summary():
    scores={r['id']:r for r in read('scores')}
    audio={r['id']:r for r in read('audio')}
    codes={r['id']:r for r in read('recode')}
    encoding={r['speaker']:r for r in read('encoding')}
    assert set(codes)==set(audio)
    panel=[]
    for s,r in people.items():
        uid=s+'_identity'
        real,rec=scores[s+'_real'],scores[uid]
        row=dict(domain=real['domain'],speaker=s,group=r['group'])
        for k in ['wer','voice','mos','seconds','f0','voiced']:
            row['original_'+k]=float(real[k])
            row['identity_'+k]=float(rec[k])
            row['delta_'+k]=float(rec[k])-float(real[k])
        row.update(encode_s=float(encoding[s]['encode_s']),decode_s=float(audio[uid]['decode_s']),
                   ema_r=float(codes[uid]['mean_r']),ema_rmse=float(codes[uid]['rmse']))
        row['rtf']=(row['encode_s']+row['decode_s'])/row['original_seconds']
        panel.append(row)
    write('reconstruction',panel)
    means=[]
    for domain in ('SAA','L2'):
        subset=[r for r in panel if r['domain']==domain]
        means.append(dict(domain=domain,n=len(subset),**{k:avg(subset,k) for k in list(panel[0])[3:]}))
        print(domain,{k:round(v,4) for k,v in means[-1].items() if k!='domain'})
    write('summary',means)
    x=means[0]
    a=CFG['a']
    checks=[dict(measure=k,value=x[k],relation=rel,threshold=(-a[param] if param=='max_mos_drop' else a[param]),passed=int(ok(x[k],a[param])))
            for k,param,rel,ok in [
                ('identity_wer','max_wer','<=',lambda x,y:x<=y),
                ('delta_wer','max_increase','<=',lambda x,y:x<=y+1e-12),
                ('identity_voice','min_voice','>=',lambda x,y:x>=y),
                ('delta_mos','max_mos_drop','>=',lambda x,y:x>=-y)]]
    val=read('validation')
    for pair in sorted({r['pair'] for r in val}):
        rows=[r for r in val if r['pair']==pair]
        ok=all(float(r['real'])>0 for r in rows)
        assert len(rows)==4 and all(bool(int(r['valid']))==ok for r in rows)
        if not ok: continue
        for g in pair.split('-'):
            sub=[r for r in rows if r['group']==g]
            assert len(sub)==2
            margin=avg(sub,'identity')
            checks.append(dict(measure=pair+' '+g,value=margin,relation='>',threshold=0,passed=int(margin>0)))
    write('gate',checks)
    passed=all(c['passed'] for c in checks)
    print('Stage A',passed,'failed criteria',[c['measure'] for c in checks if not c['passed']])
    if not passed: assert len(audio)==12
    return passed

if __name__=='__main__': summary()
