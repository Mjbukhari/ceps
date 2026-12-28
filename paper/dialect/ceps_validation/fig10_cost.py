import sys, glob, pickle; sys.path.insert(0,'/home/user/figs')
from style import *
mols,pairs=pickle.load(open('/home/user/runs/blend100/sheet.pkl','rb')); pidx={(p['i'],p['j']):p for p in pairs}
def kind(p): return ''.join(sorted('PT'[mols[x]['n_rings']==4] for x in (p['i'],p['j'])))
blocks={}
for f in glob.glob('/home/user/x/**/pair_*.npz',recursive=True):
    n=f.split('/')[-1]; blocks[(int(n[5:9]),int(n[10:14]))]=dict(np.load(f))
import matplotlib.pyplot as plt, numpy as np
fig,axs=plt.subplots(1,3,figsize=(SC1,2.7),gridspec_kw=dict(width_ratios=[0.9,0.85,2.0],wspace=0.55))
KC={'PP':PEN,'PT':'#7E6BA8','TT':TET}
ax=axs[0]; ts={}
for k,b in blocks.items(): ts.setdefault(kind(pidx[k]),[]).append(float(b['seconds'])/3600)
allt=np.concatenate(list(ts.values()))
for i,t in enumerate(['PP','PT','TT']):
    v=np.array(ts.get(t,[])); ax.scatter(np.full(len(v),i)+np.random.default_rng(i).uniform(-0.15,0.15,len(v)),v,s=14,color=KC[t],edgecolor='white',lw=0.3)
ax.axhline(allt.mean(),color='#555',lw=0.7,ls='--',label='mean 2.5 h'); ax.legend(loc='upper right',fontsize=6,handlelength=1.6,frameon=False,borderaxespad=0.3)
ax.set_xticks(range(3)); ax.set_xticklabels(['P--P','P--T','T--T']); ax.set_ylabel('TDDFT time per pair (h)'); ax.set_ylim(0,4.5); ax.tick_params(axis='x',top=False)
ax.text(-0.5,1.10,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
ax=axs[1]
tot=[allt[:0].sum()]; lab=['24','27','341']
tr=59; t27=69; tall=870
ax.bar(range(3),[tr,t27,tall],color=[TDDFT,TDDFT,NEAR],width=0.62)
for i,(v,l) in enumerate(zip([tr,t27,tall],['59 h','69 h','about\n870 h'])): ax.text(i,v*1.18,l,ha='center',va='bottom',fontsize=6.0,linespacing=1.0)
ax.set_yscale('log'); ax.set_ylim(10,10000); ax.set_xticks(range(3)); ax.set_xticklabels(lab,fontsize=6.5); ax.set_xlabel('pairs computed',fontsize=7); ax.set_ylabel('TDDFT wall time (h)'); ax.tick_params(axis='x',top=False,length=0)
ax.text(-0.55,1.10,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
ax=axs[2]
systems=[r'blend$^{*}$',r'per.\ 200',r'per.\ 500',r'per.\ 1000',r'per.\ ident.',r'anth.\ 200',r'tet.\ 200',r'tet.\ HB',r'pent.\ 200']
cert=[79,100,150,175,225,150,675,315,187]; com=[265,200,450,2200,200,900,900,900,600]; atom=[265,600,2428,4000,750,750,600,900,600]
x=np.arange(len(systems)); w=0.27
ax.bar(x-w,cert,w,color=CERT,label='certificate'); ax.bar(x,com,w,color=COM,label='centre of mass'); ax.bar(x+w,atom,w,color=NEAR,label='nearest atom')
ax.set_yscale('log'); ax.set_ylim(20,10000); ax.set_xticks(x); ax.set_xticklabels(systems,rotation=45,ha='right',rotation_mode='anchor',fontsize=6); ax.tick_params(axis='x',top=False,length=0)
ax.set_ylabel(r'pair calculations for 90\%'); ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.02),ncol=3,fontsize=6,handlelength=1,columnspacing=0.8,borderaxespad=0,frameon=False)
ax.text(-0.17,1.10,r'\textbf{(c)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig10_cost')
print(round(tr,1),round(t27,1),round(tall,1))
