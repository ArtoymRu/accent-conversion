"""Fit-only discarded engineering check: uninterrupted vs serialized-resumed AdamW."""
import io,json
import torch
from .conditional_data import R
from .conditional_train import decoder_load,head_create,load_data,select,prediction,loss_fn,frozen_hash


def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    decoder,mask=decoder_load();frozen=frozen_hash(decoder);data,_=load_data('pilot');batchdata=data[32]
    def optimizer(head):return torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.001)
    def steps(head,opt,n):
        for _ in range(n):
            index=torch.randint(0,len(batchdata['B']),(1,));batch=select(batchdata,index,'correct')
            p,r=prediction(head,'correct',batch,decoder);loss,_,_=loss_fn(p,batch['target'],r,mask)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    first=head_create('correct',90907);opt=optimizer(first);steps(first,opt,2)
    buffer=io.BytesIO();torch.save(dict(head=first.state_dict(),optimizer=opt.state_dict(),torch_rng_state=torch.get_rng_state()),buffer)
    steps(first,opt,2)
    resumed=head_create('correct',90907);other=optimizer(resumed);buffer.seek(0);state=torch.load(buffer,weights_only=True)
    resumed.load_state_dict(state['head']);other.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng_state']);steps(resumed,other,2)
    error=max(float((a-b).abs().max()) for a,b in zip(first.parameters(),resumed.parameters()))
    assert error==0 and frozen_hash(decoder)==frozen and all(p.grad is None for p in decoder.parameters())
    info=dict(resume_exact=True,max_parameter_error=error,frozen_decoder_unchanged=True,fit_only_discarded_engineering_steps=6,no_validation=True)
    (R/'resume_check.txt').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info))


if __name__=='__main__':main()
