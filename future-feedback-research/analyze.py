from collect import json,np,sha256
from scipy.stats import norm,binomtest
import matplotlib.pyplot as plt

def audit(lines,n):
    assert len(lines)==3*n
    last=0
    rows=[]
    for i in range(n):
        a,c,r=lines[3*i:3*i+3]
        j,p,d,u=json.loads(a)
        h,v=json.loads(c)
        t,b,w,out,end=json.loads(r)
        assert h==sha256(a.encode()).hexdigest() and j==i
        assert last<u<v<w<end and len(bytes.fromhex(out))==32
        assert len(p)==10 and min(p)>=0 and abs(sum(p)-1)<1e-12
        assert d==np.argmax(p) and t in range(10) and b in (0,1)
        rows.append((d,t,b,p[t]))
        last=end
    return np.array(rows).T

def simulate():
    g=np.random.default_rng(7)
    n=100000
    u=g.integers(10,size=n)
    biased=np.where(g.random(n)<.8,7,g.integers(10,size=n))
    t=g.integers(10,size=n)
    b=g.integers(2,size=n).astype(bool)
    injected=np.where(b & (g.random(n)<.1),t,u)
    guesses=dict(uniform=u,constant=np.zeros(n,int),biased=biased,leak=t,
                 shuffled=g.permutation(t),injected=injected)
    np.savetxt('simulation.csv',np.column_stack([t,b,*guesses.values()]),fmt='%d',
               delimiter=',',header='target,true,'+','.join(guesses),comments='')
    print('Simulation: true, neutral, difference')
    for name,d in guesses.items():
        y=d==t
        print(name,*np.round([y[b].mean(),y[~b].mean(),delta(y,b)],6))

def delta(x,b):
    return x[b].mean(0)-x[~b].mean(0)

def power(n,d):
    q=.1+d/2
    cutoff=1.96*np.sqrt(4*q*(1-q)/n)
    se=np.sqrt(2*(.09+(.1+d)*(.9-d))/n)
    return norm.sf((cutoff-d)/se)+norm.cdf((-cutoff-d)/se)

def interval(y,k):
    if k==0:
        test=binomtest(int(y.sum()),len(y),.1)
        print('hits, n, exact p',int(y.sum()),len(y),test.pvalue)
        return np.array(test.proportion_ci(method='wilson'))
    return y.mean()+np.array([-1,1])*1.96*y.std(ddof=1)/np.sqrt(len(y))

def main():
    simulate()
    n=json.load(open('design.json'))[1]
    d,t,b,p=audit(open('raw.jsonl').readlines(),n)
    b=b.astype(bool)
    print('prediction counts',np.bincount(d.astype(int),minlength=10))
    x=np.column_stack([d==t,p])
    interval(x[:,0],0)
    obs=delta(x,b)
    g=np.random.default_rng(42)
    null=np.array([delta(x,g.permutation(b)) for _ in range(9999)])
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                         'font.size':10,'axes.titleweight':'bold','svg.hashsalt':'fixed'})
    fig,axes=plt.subplots(2,3,figsize=(12,6.6),layout='constrained')
    colors=['#00756d','#ac4724']
    for k,title in enumerate(['Initial accuracy','Probability on future target']):
        y=x[:,k]
        ax,trace,hist=axes[k]
        m=[]
        errs=[]
        paths=[]
        for j,mask in enumerate([b,~b]):
            z=y[mask]
            m.append(z.mean())
            ci=interval(z,k)
            print(title,['true','neutral'][j],z.mean(),ci)
            errs.append(abs(ci-z.mean()))
            ax.errorbar(j,z.mean()*100,yerr=errs[-1][:,None]*100,fmt='o',capsize=5,color=colors[j])
            paths.append(np.cumsum(y*mask)/np.maximum(1,mask.cumsum()))
        bounds=obs[k]+np.array([-1,1])*np.hypot(errs[0],errs[1][::-1])
        pv=(1+(abs(null[:,k])>=abs(obs[k])-1e-14).sum())/10000
        print('difference, CI, permutation p',obs[k],bounds,pv)
        ax.set(title=title,xticks=[0,1],xticklabels=['True','Neutral'],xlim=(-.6,1.6),ylabel='Mean (%) and 95% CI')
        ax.axhline(10,ls=':',color='gray')
        i=max(np.argmax(b),np.argmax(~b))
        trace.plot(np.arange(i+1,n+1),100*(paths[0]-paths[1])[i:],lw=1,color=colors[0])
        trace.axhline(0,color='gray',ls=':')
        trace.set(title='Running difference',xlabel='Trials completed',ylabel='True − neutral (pp)')
        hist.hist(null[:,k]*100,bins=35,color='#91b6c9')
        hist.axvline(obs[k]*100,color=colors[1],label=f'Observed (p = {pv:.4f})')
        hist.legend(frameon=False,fontsize=8)
        hist.set(title='Randomized labels',xlabel='True − neutral (pp)',ylabel='Draws')
    fig.suptitle(f'SmolLM2 · {n:,} frozen-model trials',fontsize=15)
    fig.savefig('experiment.png',dpi=300)
    fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
    gap=np.linspace(0,.12,1201)
    curve=power(n,gap)
    print('power 1,2,5 pp; 80% gap',power(n,np.array([.01,.02,.05])),gap[curve>=.8][0])
    ax.plot(gap*100,curve*100,color=colors[0],lw=2)
    ax.axhline(80,ls=':',color='gray')
    ax.set(title=f'Approximate power · {n//2} per arm',xlabel='Improvement over 10% neutral accuracy (pp)',ylabel='Power (%)',ylim=(0,102))
    fig.savefig('power.png',dpi=300)

if __name__=='__main__':
    main()
