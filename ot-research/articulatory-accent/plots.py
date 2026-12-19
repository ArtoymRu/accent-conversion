"""Paired speaker-level figure. Requires only published CSV inputs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from ledger import *

ink,green,orange,light='#17373a','#00736b','#bd5122','#dee7e3'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':light})
rows=read('reconstruction')
rows.sort(key=lambda r:(r['domain']=='L2',GROUPS.index(r['group']),r['speaker']))
y=-np.arange(len(rows),dtype=float)
y[10:]-=1.15
fig,axes=plt.subplots(1,4,figsize=(13,7),gridspec_kw={'width_ratios':[1.2,1,1,.9]})
fig.subplots_adjust(left=.177,right=.96,bottom=.15,top=.79,wspace=.29)
fig.text(.04,.929,'SPARC   /   RECONSTRUCTION',fontsize=11,color=green,weight='bold')
fig.text(.04,.868,'How much survives a round trip?',size=23,fontfamily='DejaVu Serif')
for idx,(ax,label,key,bounds,ticks) in enumerate(zip(axes,
        ['Speaker cosine ↑','Word error rate ↓','Predicted MOS ↑','Movement r ↑'],
        ['voice','wer','mos','ema_r'],[(0,1),(0,.5),(1,5),(0,1)],
        [[0,.25,.5,.75,1],[0,.2,.4],[1,2,3,4,5],[0,.5,1]])):
    ax.set_title(label,loc='left',fontsize=11,weight='bold',pad=10)
    ax.set_ylim(y[-1]-.7,.8)
    ax.set_yticks(y,labels=[r['group']+'  /  '+r['speaker'] for r in rows] if idx==0 else [])
    ax.tick_params(axis='both',length=0,pad=6)
    if key=='wer':
        bounds=(0,max(.5,max(r for row in rows for r in [float(row['identity_wer']),float(row['original_wer'])])+.02))
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_xlim(bounds)
    ax.set_xticks(ticks)
    ax.spines[['left','right','top']].set_visible(False)
    ax.grid(axis='x',color=light,linewidth=.8)
    ax.axhline(-10.05,color=light,lw=1)
    for i,(v,row) in enumerate(zip(y,rows)):
        if key=='ema_r':
            end=float(row[key])
            ax.plot([0,end],[v,v],color=green,alpha=.32,lw=5,solid_capstyle='round')
            ax.text(end-.04,v+.09,f'{end:.2f}',ha='right',va='bottom',fontsize=8)
        else:
            x0,x1=[float(row[tag+'_'+key]) for tag in ['original','identity']]
            ax.plot([x0,x1],[v,v],color='#9bafa9',lw=2)
            ax.scatter([x0],[v],s=52,facecolor='white',edgecolor=green,lw=1.7,zorder=4,clip_on=False)
            ax.scatter([x1],[v],s=27,c=orange,zorder=5,clip_on=False)
    if not idx: ax.text(-.67,-10.11,'L2-ARCTIC controls',weight='bold',size=9)
fig.text(.042,.785,'Speech Accent Archive',weight='bold',size=9)
fig.text(.044,.065,'○  Original',color=green,weight='bold')
fig.text(.142,.065,'●  Reconstruction',color=orange,weight='bold')
fig.text(.31,.065,'Movement r averages 12 channel correlations after re-encoding. Each row represents one speaker.',fontsize=9)
fig.savefig('reconstruction.png',dpi=155,facecolor='white')
