"""Frozen-decoder query calibration and parameter-matched direct-head falsifier."""
import hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from .conditional_data import R,K,load_index,sha
from .temporal import load_decoder,ROOT

METHODS=['prior','shuffled','correct','direct']


def frozen_hash(decoder):
    h=hashlib.sha256()
    for name,t in decoder.state_dict().items():h.update(name.encode());h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def decoder_load():
    assert sha(ROOT/'extras')==json.load(open('configs/tlp01.json'))['extras']
    decoder,mask=load_decoder(load_file(ROOT/'extras'))
    decoder.requires_grad_(False);decoder.eval()
    return decoder,mask


class LowRank(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(768,8,bias=False);self.up=nn.Linear(8,768,bias=False)
        nn.init.normal_(self.down.weight,std=1/math.sqrt(768));nn.init.zeros_(self.up.weight)
    def forward(self,B):return self.up(self.down(B))


class Prior(nn.Module):
    def __init__(self):super().__init__();self.knots=nn.Parameter(torch.zeros(16,768))
    def forward(self,B):
        length=B.shape[1];u=(torch.arange(length,dtype=B.dtype)+2)/(length+3)*15
        left=u.floor().long();right=(left+1).clamp_max(15);a=(u-left)[:,None]
        return ((1-a)*self.knots[left]+a*self.knots[right])[None].expand(len(B),-1,-1)


class Direct(nn.Module):
    def __init__(self):
        super().__init__();self.q=nn.Linear(768,4,bias=False);self.k=nn.Linear(768,4,bias=False);self.v=nn.Linear(768,4,bias=False);self.out=nn.Linear(4,768,bias=False)
        for layer in [self.q,self.k,self.v]:nn.init.normal_(layer.weight,std=1/math.sqrt(768))
        nn.init.zeros_(self.out.weight)
    def forward(self,B,base,visible):
        logits=torch.einsum('bld,btd->blt',self.q(B),self.k(base))*.5
        weights=logits.masked_fill(~visible[:,None],-1e4).softmax(-1)
        return self.out(weights@self.v(base))


def head_create(method,seed):
    torch.manual_seed(seed);head=Direct() if method=='direct' else Prior() if method=='prior' else LowRank()
    assert sum(p.numel() for p in head.parameters())==12288
    return head


def load_data(role):
    idx=load_index(role);out={};mapping_rows=[]
    for length,g in idx.groupby('horizon'):
        payload=[]
        for row in g.itertuples():
            assert sha(row.path)==row.cache_sha256
            with np.load(row.path,allow_pickle=False) as z:payload.append({k:z[k] for k in ['base','visible','B','target','original','Boundary']})
        tensors={k:torch.from_numpy(np.stack([x[k] for x in payload])).float() if k!='visible' else torch.from_numpy(np.stack([x[k] for x in payload])).bool() for k in payload[0]}
        labels=g.reset_index(drop=True);tensors['labels']=labels
        r=np.random.default_rng(1707)
        for shift in r.permutation(np.arange(1,len(labels))):
            order=np.roll(np.arange(len(labels)),int(shift))
            speaker_changed=np.all(labels.speaker.to_numpy()!=labels.speaker.to_numpy()[order])
            text_changed=np.all(labels.utterance.to_numpy()!=labels.utterance.to_numpy()[order])
            if speaker_changed and (text_changed or role=='pilot'):break
        else:raise RuntimeError('No valid fixed nuisance-preserving shuffle')
        for i,j in enumerate(order):
            left=labels.iloc[i];right=labels.iloc[int(j)]
            mapping_rows.append(dict(role=role,horizon=int(length),target_sha256=left.sha256,conditioning_sha256=right.sha256,target_speaker=left.speaker,conditioning_speaker=right.speaker,target_utterance=left.utterance,conditioning_utterance=right.utterance))
        tensors['shuffle']=torch.from_numpy(order);out[int(length)]=tensors
    temp=R/('shuffle_'+role+'.part.csv');pd.DataFrame(mapping_rows).to_csv(temp,index=False);temp.replace(R/('shuffle_'+role+'.csv'))
    return out,sha(R/('cache_'+role+'.csv'))


def prediction(head,method,batch,decoder):
    if method=='direct':return head(batch['B'],batch['base'],batch['visible']),None
    B=batch.get('shuffled_B',batch['B']) if method=='shuffled' else batch['B']
    residual=head(B);base=batch['base']+F.pad(residual,(0,0,12,12))
    return decoder(base,torch.ones(base.shape[:2],dtype=torch.bool))[:,12:12+B.shape[1]],residual


def select(data,indices,method):
    out={k:v[indices] for k,v in data.items() if isinstance(v,torch.Tensor) and k!='shuffle'}
    if method=='shuffled':out['shuffled_B']=data['B'][data['shuffle'][indices]]
    return out


def loss_fn(pred,target,residual,mask):
    nmse=((pred-target).square().sum((1,2))/target.square().sum((1,2))).mean()
    penalty=pred.new_zeros(()) if residual is None else .001*(residual.square().mean()/mask.square().mean().clamp_min(1e-8))
    return nmse+penalty,nmse,penalty


def atomic_pt(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.part.pt');torch.save(payload,tmp);tmp.replace(path)


def pilot():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);decoder,mask=decoder_load();before=frozen_hash(decoder)
    data,index_sha=load_data('pilot');config=json.load(open('configs/tlp07.json'));checks=[];bench=[]
    for method in METHODS:
        head=head_create(method,17);opt=torch.optim.AdamW(head.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
        first=data[32];batch=select(first,torch.arange(2),method);pred,residual=prediction(head,method,batch,decoder)
        if method!='direct':torch.testing.assert_close(pred,batch['original'],atol=0,rtol=0)
        else:assert pred.count_nonzero()==0
        loss,_,_=loss_fn(pred,batch['target'],residual,mask);loss.backward()
        assert all(p.grad is None for p in decoder.parameters())
        grad=sum(float(p.grad.square().sum()) for p in head.parameters() if p.grad is not None)**.5;assert grad>0
        if method in ['correct','shuffled']:assert head.up.weight.grad.abs().sum()>0 and head.down.weight.grad.count_nonzero()==0
        checks.append(dict(method=method,trainable_parameters=12288,initial_gradient_norm=grad,identity_or_zero=True,frozen_gradients_absent=True))
        opt.zero_grad(set_to_none=True);start=time.perf_counter()
        for step in range(20):
            length=[8,32][step%2];a=data[length];indices=torch.arange(12)%len(a['B']);batch=select(a,indices,method)
            pred,residual=prediction(head,method,batch,decoder);loss,_,_=loss_fn(pred,batch['target'],residual,mask)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        seconds=(time.perf_counter()-start)/20
        assert frozen_hash(decoder)==before and all(p.grad is None for p in decoder.parameters())
        with torch.no_grad():
            pp,rr=prediction(head,method,batch,decoder)
        bench.append(dict(method=method,seconds_per_step=seconds,last_fit_nmse=float(loss_fn(pp,batch['target'],rr,mask)[1]),residual_rms=float(rr.square().mean().sqrt()) if rr is not None else 0))
    manifest=pd.read_csv(R/'manifest.csv');n=int(manifest.role.eq('fit').sum());steps_per_epoch=2*math.ceil(n/config['batch'])
    seconds_epoch_all_seeds=steps_per_epoch*len(config['seeds'])*sum(row['seconds_per_step'] for row in bench)
    epochs=min(200,int(2700/seconds_epoch_all_seeds)//10*10)
    assert epochs>=50,'Pilot predicts the minimal schedule exceeds budget; pause before fitting'
    geometry=dict(mask_rms=float(mask.square().mean().sqrt()),B_rms=float(data[32]['B'].square().mean().sqrt()),visible_rms=float(data[32]['base'][data[32]['visible']].square().mean().sqrt()),target_rms=float(data[32]['target'].square().mean().sqrt()),peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,pilot_cache_index_sha256=index_sha,frozen_decoder_sha256=before,estimated_all_fit_s=epochs*seconds_epoch_all_seeds,discarded_pilot_steps_per_method=20)
    pd.DataFrame(checks).to_csv(R/'preflight.csv',index=False);pd.DataFrame(bench).to_csv(R/'pilot_timing.csv',index=False);(R/'pilot_geometry.txt').write_text(json.dumps(geometry,indent=2)+'\n')
    training=dict(epochs=epochs,batch=config['batch'],lr=config['lr'],weight_decay=config['weight_decay'],query_penalty=config['query_penalty'],seeds=config['seeds'],methods=METHODS,per_fit_budget_s=600,total_budget_s=3600,feature_config_sha256=sha('configs/tlp07.json'),pilot_geometry_sha256=sha(R/'pilot_geometry.txt'))
    Path('configs/tlp07_training.json').write_text(json.dumps(training,indent=2)+'\n');print(pd.DataFrame(bench).to_string(index=False));print(json.dumps(geometry));print('Frozen proposed epochs',epochs)


def train():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);c=json.load(open('configs/tlp07_training.json'));config_sha=sha('configs/tlp07_training.json')
    decoder,mask=decoder_load();decoder_sha=frozen_hash(decoder);data,index_sha=load_data('fit');allstart=time.perf_counter();fits=[]
    spent_on_entry=sum(float(torch.load(p,weights_only=True)['elapsed_s']) for p in (K/'heads').glob('*.pt')) if (K/'heads').exists() else 0.
    for seed in c['seeds']:
        for method in c['methods']:
            path=K/'heads'/f'{method}-{seed}.pt';head=head_create(method,seed);opt=torch.optim.AdamW(head.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);completed=0;elapsed_prior=0;curves=[]
            if path.exists():
                old=torch.load(path,weights_only=True);assert old['config_sha256']==config_sha and old['fit_cache_index_sha256']==index_sha
                head.load_state_dict(old['head']);opt.load_state_dict(old['optimizer']);torch.set_rng_state(old['torch_rng_state']);completed=old['epoch'];elapsed_prior=old['elapsed_s'];curves=old['curves']
            start=time.perf_counter()
            for epoch in range(completed,c['epochs']):
                sums=[]
                for length in sorted(data):
                    a=data[length];generator=torch.Generator().manual_seed(seed+epoch*1009+length)
                    order=torch.randperm(len(a['B']),generator=generator)
                    for offset in range(0,len(order),c['batch']):
                        batch=select(a,order[offset:offset+c['batch']],method)
                        pred,residual=prediction(head,method,batch,decoder);loss,nmse,penalty=loss_fn(pred,batch['target'],residual,mask)
                        assert torch.isfinite(loss)
                        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sums.append((len(batch['B']),float(nmse.detach()),float(penalty.detach())))
                count=sum(x[0] for x in sums);curves.append(dict(epoch=epoch+1,nmse=sum(n*v for n,v,p in sums)/count,penalty=sum(n*p for n,v,p in sums)/count))
                elapsed=elapsed_prior+time.perf_counter()-start
                budget=elapsed>c['per_fit_budget_s'] or time.perf_counter()-allstart+spent_on_entry>c['total_budget_s']
                if (epoch+1)%25==0 or epoch+1==c['epochs'] or budget:
                    assert frozen_hash(decoder)==decoder_sha and all(p.grad is None for p in decoder.parameters())
                    atomic_pt(path,dict(head=head.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,elapsed_s=elapsed,curves=curves,config_sha256=config_sha,fit_cache_index_sha256=index_sha,frozen_decoder_sha256=decoder_sha,method=method,seed=seed,torch_rng_state=torch.get_rng_state(),complete=epoch+1==c['epochs']))
                    pd.DataFrame(curves).to_csv(R/f'learning_{method}_{seed}.csv',index=False)
                    print(method,seed,'epoch',epoch+1,'nmse',round(curves[-1]['nmse'],5),'elapsed',round(elapsed,2),flush=True)
                if budget and epoch+1<c['epochs']:raise TimeoutError('Training budget reached; atomic checkpoint saved, no validation scored')
            elapsed=elapsed_prior+time.perf_counter()-start;fits.append(dict(method=method,seed=seed,epochs=c['epochs'],elapsed_s=elapsed,parameters=12288,head_sha256=sha(path),config_sha256=config_sha,fit_cache_index_sha256=index_sha,complete=True))
            pd.DataFrame(fits).to_csv(R/'fits.csv',index=False)
    print('All fits complete',len(fits),'wall_s',time.perf_counter()-allstart,'peak_rss_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    import sys
    pilot() if sys.argv[1]=='pilot' else train()
