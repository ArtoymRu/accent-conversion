import os,json,time,secrets,signal,sys
from hashlib import sha256
import numpy as np

def prompt(i):
    return f"<|im_start|>user\nTrial {i}. Predict the next random digit (0 to 9). Answer with one digit.<|im_end|>\n<|im_start|>assistant\n"

def follow(d,t,b):
    return str(d)+"<|im_end|>\n<|im_start|>user\n"+(f"The target was {t}." if b else "Trial recorded.")+"<|im_end|>\n<|im_start|>assistant\n"

def model():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('/tmp/tokenizer.json')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    s=ort.InferenceSession('/tmp/model_quantized.onnx',opt,providers=['CPUExecutionProvider'])
    def encode(x):
        return tok.encode(x,add_special_tokens=False).ids
    digits=[encode(str(i))[0] for i in range(10)]
    assert len(set(digits))==10
    def run(x):
        ids=np.array([encode(x)])
        data=dict(input_ids=ids,attention_mask=np.ones_like(ids),position_ids=np.arange(ids.size)[None,:])
        data.update({a.name:np.empty((1,3,0,64),np.float32) for a in s.get_inputs()[3:]})
        return s.run(['logits'],data)[0][0,-1]
    def predict(i):
        x=prompt(i)
        for j,d in enumerate(digits):
            assert encode(x+str(j))==encode(x)+[d]
        z=run(x)[digits].astype(float)
        p=np.exp(z-z.max())
        return (p/p.sum()).tolist()
    return predict,run

def save(f,row):
    line=json.dumps(row)+'\n'
    f.write(line)
    f.flush()
    os.fsync(f.fileno())
    return sha256(line.encode()).hexdigest()

def trial(i,f,predict,run,draw=secrets.randbelow):
    p=predict(i)
    d=int(np.argmax(p))
    h=save(f,[i,p,d,time.monotonic_ns()])
    save(f,[h,time.monotonic_ns()])
    t=draw(10)
    b=draw(2)
    start=time.monotonic_ns()
    out=run(prompt(i)+follow(d,t,b))
    assert np.isfinite(out).all()
    save(f,[t,b,start,sha256(out.tobytes()).hexdigest(),time.monotonic_ns()])

if __name__=='__main__':
    bench=sys.argv[1]=='bench'
    if not bench:
        seconds,n=json.load(open('design.json'))
        signal.alarm(int(3600-10*seconds))
    predict,run=model()
    if bench:
        start=time.monotonic()
        for i in range(10):
            run(prompt(i)+follow(np.argmax(predict(i)),0,i%2))
        seconds=(time.monotonic()-start)/10
        with open('design.json','x') as f:
            save(f,[seconds,min(1000,int(3000/seconds))])
    else:
        with open('raw.jsonl','x') as f:
            for i in range(n):
                trial(i,f,predict,run)
