"""Plot paired speaker-level results from committed CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from panel import C, read

INK="#15324b"
METHODS={"global_centroid":("Global centroid","#3377b1"),
         "global_ot":("Global OT","#b35c15"),
         "phone_centroid":("Phone centroid","#00796b"),
         "phone_ot":("Phone OT","#a43f75"),
         "phone_shrink":("Phone shrinkage","#7059aa")}
plt.rcParams.update({"text.color":INK,"font.size":10,"axes.spines.right":False,
                     "axes.spines.top":False,"axes.edgecolor":"#aab8c2",
                     "axes.titleweight":"bold","axes.titlepad":10,"axes.labelpad":6,
                     "axes.labelcolor":INK,"axes.grid":True,"grid.color":"#e4ebef",
                     "xtick.color":INK,"ytick.color":INK,"axes.axisbelow":True})


def panels():
    fig,axes=plt.subplots(1,2,figsize=(11,5.1))
    for ax,(source,speaker) in zip(axes,C["held"].items()):
        other=next(k for k in C["held"] if k!=source)
        ax.set_title(f"{speaker}    {source} → {other}")
    return fig,axes


def finish(fig,name,title,note,legend=False):
    fig.text(.06,.935,title,weight="bold",fontsize=16)
    fig.text(.06,.865,note)
    if legend:
        items=[Line2D([],[],color=c,lw=2,label=n) for n,c in METHODS.values()]
        fig.legend(handles=items,ncol=5,loc="lower center",frameon=False,bbox_to_anchor=(.5,.01))
    fig.subplots_adjust(top=.73,bottom=.21 if legend else .14,left=.17 if not legend else .095,
                        right=.96,wspace=.32)
    fig.savefig(Path("figures")/name,dpi=150)
    plt.close(fig)


def paths():
    fig,axes=panels()
    for ax,src in zip(axes,C["held"]):
        rows=[r for r in read("summary") if r["source"]==src]
        ref=next(r for r in rows if r["method"]=="identity")
        for name,(_,color) in METHODS.items():
            seq=[ref]+[r for r in rows if r["method"]==name]
            x,y=np.array([[float(r[k])-float(ref[k]) for k in ["margin","cosine"]] for r in seq]).T
            ax.plot(x,y,color=color,linewidth=1.4)
            ax.scatter(x[1:],y[1:],s=45,facecolors=["white",color],edgecolors=color,zorder=3)
        ax.scatter(0,0,color=INK,marker="D",s=45,zorder=4)
        ax.axvline(0,color=INK,lw=.6)
        ax.set(xlabel="Change in target margin",ylabel="Change in source cosine")
        ax.margins(.12)
    finish(fig,"01_tradeoff.png","Accent score and source voice similarity",
           "Changes from identity (diamond) at half (open) and full strength (filled). Each panel uses its own scale.",True)


def spread():
    fig,axes=panels()
    for ax,src in zip(axes,C["held"]):
        rows=[r for r in read("geometry") if r["source"]==src]
        ref=float(next(r for r in rows if r["method"]=="identity")["trace"])
        for i,(name,(_,color)) in enumerate(METHODS.items()):
            x=[100*float(r["trace"])/ref for r in rows if r["method"]==name]
            ax.plot(x,[i,i],color=color)
            ax.scatter(x,[i,i],s=60,facecolors=["white",color],edgecolors=color,zorder=3)
        ax.set(yticks=range(5),yticklabels=[a[0] for a in METHODS.values()] if src==list(C["held"])[0] else [],
               xlabel="Trace retained (%)",ylim=(4.6,-.6),xlim=(-3,110))
        ax.axvline(100,color=INK,ls=":",lw=1.2)
    finish(fig,"02_trace.png","Speech-frame variance after editing",
           "The dotted line is identity. Open and filled markers show half and full strength. Overlapping values share a marker.")


def diagnostics():
    fig,axes=panels()
    chosen=[r["phone"] for r in read("coverage") if int(r["diagnostic"])]
    names=["identity",*METHODS]
    for ax,src in zip(axes,C["held"]):
        rows=[r for r in read("phone_summary") if r["source"]==src and float(r["strength"])!=.5]
        data=np.array([[float(next(r["target_tv"] for r in rows if r["phone"]==p and r["method"]==n))
                        for p in chosen] for n in names])
        ax.grid(False)
        ax.imshow(data,cmap="Blues",vmin=0,vmax=1,aspect="auto")
        for (i,j),v in np.ndenumerate(data):
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if v>.58 else INK)
        ax.set(xticks=range(4),xticklabels=chosen,yticks=range(6),
               yticklabels=["Identity"]+[a[0] for a in METHODS.values()] if src==list(C["held"])[0] else [])
    finish(fig,"03_phones.png","Phone predictions compared with the real target",
           "Total variation distance at full strength. Lower means closer prediction distributions for that canonical phone.")


if __name__=="__main__":
    paths()
    spread()
    diagnostics()
