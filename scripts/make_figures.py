"""Redraw the paper's figures and print its main table numbers from results/runs/.
Usage: python scripts/make_figures.py"""
import glob, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W = str(ROOT / "results" / "runs")
OUT = ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.bbox": "tight"})
R = {}
for f in glob.glob(W + "/*.json"):
    r = json.load(open(f)); a = r["args"]
    R.setdefault((a["dataset"], a["arch"], a["condition"]), {})[a["seed"]] = r
D=["beauty","sports","toys","videogames"]; N=["Beauty","Sports","Toys","Video Games"]
def vals(d,arch,c,g="all"): return np.array([R[(d,arch,c)][s]["test"][g]["ndcg@10"] for s in sorted(R[(d,arch,c)])])
def users(d,arch,c):
    suf="_encdec" if arch=="encdec" else ""
    zs=[np.load(f"{W}/{d}_{c}_seed{s}{suf}_peruser.npz") for s in (0,1,2)]
    return np.mean([z["ndcg"] for z in zs],axis=0), zs[0]["popular"]
def boot(x,n=10000):
    rng=np.random.default_rng(0); m=np.array([x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)])
    return x.mean(), *np.percentile(m,[2.5,97.5])

conds=[("kmeans","k-means","#1F5A96",""),("balanced","balanced","#8DB8E2",""),("kmeans-shuffled","k-means, shuffled","#8A8A8A","///"),("balanced-shuffled","balanced, shuffled","#CFCFCF","///")]
fig,axs=plt.subplots(2,1,figsize=(6.8,4.2),layout="constrained",sharey=True)
for ax,arch,ds,title in [(axs[0],"decoder",D,"Decoder-only"),(axs[1],"encdec",D[:3],"Encoder-decoder")]:
    for j,(c,lab,col,h) in enumerate(conds):
        for i,d in enumerate(ds):
            x=i+(j-1.5)*0.2; v=vals(d,arch,c)
            ax.bar(x,v.mean(),0.19,color=col,hatch=h,edgecolor="#333333",linewidth=0.5,label=lab if i==0 else None)
            ax.plot([x]*3,v,"o",ms=2.2,color="black")
    ax.set_xticks(range(len(ds)),N[:len(ds)]); ax.set_xlim(-0.5,3.5); ax.set_ylabel("Test NDCG@10"); ax.set_title(title)
    ax.set_ylim(0,0.042)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=4)
fig.savefig(OUT / "fig1_similarity_vs_balance.png",dpi=300); plt.close(fig)

fig,ax=plt.subplots(figsize=(3.4,2.6),layout="constrained")
for d,n,col,mk in zip(D,N,["#1F5A96","#C2571A","#2E7D4F","#6A3D9A"],"osD^"):
    base=vals(d,"decoder","kmeans").mean()
    y=[vals(d,"decoder",c).mean()/base for c in ["kmeans","kmeans-shuf3","kmeans-shuf2","kmeans-shuffled"]]
    ax.plot(range(4),y,marker=mk,color=col,label=n); print(n,[round(float(v),3) for v in y])
ax.set_xticks(range(4),["none","level 3","levels 2–3","all levels"]); ax.set_xlabel("Levels whose meaning is destroyed"); ax.set_ylabel("NDCG@10 relative to intact"); ax.set_ylim(0,1.15); ax.legend(loc="lower left")
fig.savefig(OUT / "fig2_depth.png",dpi=300); plt.close(fig)

ch={"beauty":"mask011","sports":"mask011","toys":"mask001"}
fig,ax=plt.subplots(figsize=(3.4,2.6),layout="constrained")
for k,(other,lab,col,mk,off) in enumerate([("kmeans","vs plain k-means","#1F5A96","o",-0.14),("balanced","vs fully balanced","#C2571A","s",0.14)]):
    for i,d in enumerate(D[:3]):
        a,pop=users(d,"decoder",ch[d]); b,_=users(d,"decoder",other); m,lo,hi=boot((a-b)[~pop])
        seeds=vals(d,"decoder",ch[d],"rare")-vals(d,"decoder",other,"rare")
        ax.errorbar(i+off,m,[[m-lo],[hi-m]],fmt=mk,color=col,capsize=2,label=lab if i==0 else None)
        ax.plot([i+off+0.08]*3,seeds,".",color="#555555",ms=3)
        print(d,other,ch[d],round(m,5),round(lo,6),round(hi,6),np.round(seeds,5))
ax.axhline(0,color="#444444",lw=0.8,ls="--"); ax.set_xticks(range(3),[f"Beauty\n(levels 2,3)","Sports\n(levels 2,3)","Toys\n(level 3)"]); ax.set_ylabel("Gain in rare-item NDCG@10"); ax.legend(loc="upper left"); ax.set_ylim(-0.0006,0.0049)
fig.savefig(OUT / "fig3_level_selective.png",dpi=300); plt.close(fig)

fig,axs=plt.subplots(1,4,figsize=(6.8,2.2),layout="constrained",sharey=True)
for ax,d,n in zip(axs,D,N):
    for c,col,cl in [("kmeans","#1F5A96","intact"),("kmeans-shuffled","#777777","shuffled")]:
        for g,ls,mk in [("popular","-","o"),("rare","--","s")]:
            y=np.mean([R[(d,"decoder",c)][s]["survival"][g] for s in (0,1,2)],axis=0)
            ax.plot(range(1,len(y)+1),y,ls=ls,marker=mk,ms=3,color=col,label=f"{cl}, {g}"); print(d,c,g,np.round(y,3))
    ax.set_title(n); ax.set_xticks([1,2,3,4]); ax.set_xlabel("Code position"); ax.set_ylim(-0.03,0.85)
axs[0].set_ylabel("Correct item still in beam")
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncols=4)
fig.savefig(OUT / "fig4_beam_survival.png",dpi=300); plt.close(fig)

for arch,ds in [("decoder",D),("encdec",D[:3])]:
    for d in ds:
        for c in ["kmeans","balanced","kmeans-shuffled","balanced-shuffled"]:
            print("TAB",arch,d,c," ".join(f"{np.mean([R[(d,arch,c)][s]['test'][g][m] for s in (0,1,2)]):.4f}" for g,m in [("all","recall@10"),("all","ndcg@10"),("popular","ndcg@10"),("rare","ndcg@10")]))
for d in D: print("BASE",d,{k:{g:round(v[g]["ndcg@10"],4) for g in ("all","popular","rare")} for k,v in R[(d,"decoder","kmeans")][0]["baselines"].items()}, R[(d,"decoder","kmeans")][0]["baselines"]["last-item co-occurrence"]["all"]["recall@10"])
caps={}
for (d,a,c),s in R.items():
    for r in s.values(): caps[a]=caps.get(a,0)+(r["epochs"]>=200)
print("capped",caps)