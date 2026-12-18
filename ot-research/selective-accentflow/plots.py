"""Recreate the three figures from the public CSV archive."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from panel import read,C
from summarize import groupby

ink='#143b43'
palette={'global':'#798b93','phone':'#4179be','selective':'#008066','matched':'#bf542b'}
labels=['Global','Phoneme','Selective','Magnitude-matched']
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
                     'axes.edgecolor':'#bfd0d1','axes.axisbelow':True,'font.size':10,
                     'grid.color':'#dee7e6','axes.titleweight':'bold','axes.titlecolor':ink})

def title(fig,a,b):
    fig.text(.04,.935,a,fontsize=19,weight='bold')
    fig.text(.04,.885,b,fontsize=11)

def stability():
    data=[]
    for d in C['directions']:
        for src,tgt in C['directions'][d]:
            if src=='Spanish': continue  # reversed sign of the same contrast
            for selected in ['1','0']:
                def take(what,col,flag):
                    return [float(r[col]) for r in read(d+'_'+what) if
                            r['source']==src and r['target']==tgt and r[flag]==selected]
                data.append((d+'    '+src+' → '+tgt,selected,take('weights','pair_cos','weight'),
                             take('held','held_cos','selected')))
    fig,axes=plt.subplots(1,2,figsize=(12,6.3))
    title(fig,'Do the same phones move in the same direction?',
          'Cosine between independent speaker contrasts. Each dot is a phone. Diamonds mark unweighted means.')
    for j,ax in enumerate(axes):
        for i,r in enumerate(data):
            x=r[j+2]
            color=palette['selective' if r[1]=='1' else 'global']
            y=2.5*(i//2)+(i%2)*.66
            ax.scatter(x,[y]*len(x),color=color,alpha=.6,s=26)
            if x: ax.scatter(np.mean(x),y,color=color,edgecolor='white',marker='D',s=82,zorder=4)
        ax.set_yticks(np.arange(5)*2.5+.33,labels=[d[0] for d in data[::2]] if j==0 else [])
        ax.tick_params(axis='y',length=0,pad=9)
        ax.set_title(['Disjoint training pairs','Training mean vs unseen voices'][j],pad=10)
        ax.axvline(0,color=ink,lw=.9)
        ax.set(xlim=(-.65,1.0),ylim=(11.5,-.8))
        ax.grid(axis='x')
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=l) for c,l in
                        [(palette['selective'],'Selected'),(palette['global'],'Other supported phones')]],
               loc='lower center',ncol=2,frameon=False)
    fig.subplots_adjust(top=.77,bottom=.13,left=.23,right=.96,wspace=.12)
    fig.savefig('figures/stability.png',dpi=145);plt.close(fig)


def curves():
    fig,axes=plt.subplots(3,3,figsize=(12.5,9.4))
    title(fig,'Accent score and voice preservation by source',
          'Each line starts at identity (black diamond) and follows 25%, 50%, 75% and 100%. Panel ranges vary.')
    for ax,((d,s,t,sp),rows) in zip(axes.flat,groupby(read('summary'),'domain','source','target','speaker').items(),strict=True):
        ref=next(r for r in rows if r['method']=='identity')
        for method,color in palette.items():
            series=[ref]+[r for r in rows if r['method']==method]
            x=[float(r['gain']) for r in series]
            y=[float(r['voice'])-float(ref['voice']) for r in series]
            ax.plot(x,y,'-o',lw=1.7,color=color,ms=4,mfc='white')
            ax.scatter(x[-1],y[-1],s=24,color=color,zorder=3)
        ax.scatter(0,0,marker='D',c=ink,s=29,zorder=5)
        ax.axvline(0,color=ink,lw=.65);ax.grid()
        ax.locator_params(axis='both',nbins=4)
        ax.set_title(sp+'  ·  '+s+' → '+t,fontsize=10.5)
        ax.margins(.13)
    fig.text(.025,.44,'Change in speaker cosine',rotation=90,ha='center',va='center',fontsize=11)
    fig.text(.5,.07,'Change in target accent margin',ha='center',fontsize=11)
    fig.legend(handles=[Line2D([],[],color=c,lw=2,label=l) for c,l in zip(palette.values(),labels)],
               loc='lower center',ncol=4,frameon=False)
    fig.subplots_adjust(top=.82,bottom=.14,left=.10,right=.97,hspace=.49,wspace=.35)
    fig.savefig('figures/tradeoffs.png',dpi=145);plt.close(fig)


def local():
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    title(fig,'Where did the decoded spectrum change?',
          'Full-strength edit vs identity in dB. Points average phone-by-sentence observations within each voice.')
    rows=sum([read(d+'_acoustics') for d in C['directions']],[])
    for j,ax in enumerate(axes):
        ticks=[]
        for i,((sp,tgt),group) in enumerate(groupby(rows,'speaker','target').items()):
            ticks.append(sp+' → '+tgt)
            for k,(method,c) in enumerate(palette.items()):
                x=[float(r['change_db']) for r in group if r['method']==method and float(r['strength'])==1 and int(r['selected'])==1-j]
                if x: ax.scatter(x[0],i+(k-1.5)*.14,color=c,s=31)
        ax.set_yticks(range(len(ticks)),labels=[] if j else ticks)
        ax.set_title(['Selected phones','Other supported phones'][j],pad=9)
        ax.invert_yaxis();ax.grid();ax.tick_params(axis='y',length=0,pad=8)
    limit=max(ax.get_xlim()[1] for ax in axes)
    for ax in axes: ax.set_xlim(0,limit)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=l) for c,l in zip(palette.values(),labels)],
               loc='lower center',ncol=4,frameon=False)
    fig.subplots_adjust(top=.76,bottom=.14,left=.21,right=.96,wspace=.08)
    fig.savefig('figures/spectra.png',dpi=145);plt.close(fig)

if __name__=='__main__':
    stability();curves();local()
