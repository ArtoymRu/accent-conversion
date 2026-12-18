"""Balanced training banks and out-of-sample entropic barycentres."""
import numpy as np
from scipy.special import softmax

from panel import C, P, PHONES, read, save, selected, sha


def load_frames(r):
    with np.load(P/"frames"/(r["key"]+".npz")) as f:
        return f["x"],f["c"]


def speech(r):
    x,c=load_frames(r)
    return x[c>=0]


def offset(sp, role):
    return np.vstack([speech(r) for r in selected(role) if r["speaker"]==sp]).mean(0,dtype=float)


def banks():
    """Equal speaker weight in each phone and identical rows across map families."""
    rng=np.random.default_rng(C["seed"])
    counts=read("coverage")
    people=sum(C["fit"].values(),[])
    frames={}
    for r in read("features"):
        assert sha(P/"frames"/(r["key"]+".npz"))==r["sha256"]
    for s in people:
        mu=offset(s,"calibrate")
        seq=[load_frames(r) for r in selected("fit") if r["speaker"]==s]
        frames[s]=(np.vstack([x for x,c in seq])-mu,np.concatenate([c for x,c in seq]))
    rows=[]
    out={}
    for g,group in C["fit"].items():
        cells={}
        for i,r in enumerate(counts):
            if not int(r["supported"]):
                continue
            n=min(C["cap_per_cell"],*(int(r[s]) for s in people))
            cell=[]
            for s in group:
                x,c=frames[s]
                idx=np.flatnonzero(c==i)
                assert len(idx)==int(r[s])
                chosen=rng.choice(idx,n,replace=False)
                rows.append(dict(group=g,speaker=s,phone=PHONES[i],count=n,
                                 indices=" ".join(map(str,chosen))))
                cell.append(x[chosen])
            cells[i]=np.vstack(cell)
        out[g]=cells
    save("bank",rows)
    return out


def costs(a,b):
    return (a*a).sum(1)[:,None]+(b*b).sum(1)-2*(a@b.T)


def fit(a,b,epsilon):
    """Uniform Sinkhorn via positive kernels, checking both marginals."""
    k=np.exp(-costs(a,b)/epsilon)
    assert k.min()>0
    v=np.ones(len(b))
    for i in range(1,2001):
        u=(1/len(a))/(k@v)
        v=(1/len(b))/(k.T@u)
        error=max(abs(u*(k@v)-1/len(a)).max(),abs(v*(k.T@u)-1/len(b)).max())
        if error<1e-10:
            break
    else:
        raise ArithmeticError("marginals did not converge")
    ma,mb=a.mean(0),b.mean(0)
    logv=np.log(v)
    def bary(z):
        return softmax(logv-costs(z,b)/epsilon,axis=1)@b
    train=bary(a)
    trace=lambda x:x.var(0,ddof=1).sum()
    scale=np.sqrt(trace(train)/trace(a))
    stats=dict(n=len(a),epsilon=epsilon,iterations=i,gap=error,
               mean_error=np.max(abs(train.mean(0)-mb)),scale=scale,
               source_trace=trace(a),bary_trace=trace(train),shrink_trace=trace(mb+scale*(a-ma)))
    return (ma,mb,bary,scale),stats


def transform(z,model):
    ma,mb,bary,scale=model
    return z+(mb-ma),bary(z),mb+scale*(z-ma)


def endpoints(x,c,mu,a,b,src):
    """Restore the source offset inside supported segments. Else copy exactly."""
    support=np.isin(c,list(a))
    z=x[support]-mu
    labels=c[support]
    aa,bb=np.vstack(list(a.values())),np.vstack(list(b.values()))
    eps=C["epsilon_ratio"]*np.median(costs(aa,bb))
    global_model,diag=fit(aa,bb,eps)
    fits=[dict(source=src,cell="all",**diag)]
    means,ot,_=transform(z,global_model)
    shifts,local,shrink=[np.empty_like(z) for _ in range(3)]
    for p in a:
        model,diag=fit(a[p],b[p],eps)
        fits.append(dict(source=src,cell=PHONES[p],**diag))
        m=labels==p
        if m.any():
            shifts[m],local[m],shrink[m]=transform(z[m],model)
    result={}
    for name,y in zip(["global_centroid","global_ot","phone_centroid","phone_ot","phone_shrink"],
                      [means,ot,shifts,local,shrink]):
        w=x.astype(float)
        w[support]=y+mu
        result[name]=w
    return result,fits


def paths(x,edits):
    yield "identity",0,x
    for name,end in edits.items():
        for lam in C["strengths"]:
            yield name,lam,(x+lam*(end-x)).astype(np.float32)


def geometry(z,x,c):
    """All speech, including unsupported phones. Measure drift relative to identity."""
    q=c>=0
    y=z[q].astype(float)
    delta=y-x[q]
    eigen=np.linalg.eigvalsh(np.cov(y.T))
    p=eigen[eigen>0]/eigen[eigen>0].sum()
    within=sum(((y[c[q]==k]-y[c[q]==k].mean(0))**2).sum() for k in np.unique(c[q]))
    return dict(speech_frames=len(y),trace=eigen.sum(),rank=np.exp(-p@np.log(p)),
                within_phone_variance=within/len(y),displacement=np.linalg.norm(delta,axis=1).mean(),
                centre_drift=np.linalg.norm(delta.mean(0)))
