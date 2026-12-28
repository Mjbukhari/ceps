import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D
# ---------------- Fig 6: model accuracy from Table (elements)
el=[r'$J$',r'LE--CT',r'$E_{\rm CT}$',r'$\varepsilon$']
loo=[2.0,1.7,12.2,4.5]; mx=[9.6,20.1,53.9,30.0]; bl=[1.4,1.1,11.1,2.5]
span=[70.3,439.3,1867.7,1432.6]   # training ranges (meV), rebuilt models: J, LE-CT, CT, site (both LE states)
fig,axs=plt.subplots(1,2,figsize=(SC1,2.3),gridspec_kw=dict(width_ratios=[1.35,1],wspace=0.35))
ax=axs[0]; x=np.arange(4); w=0.36
ax.bar(x-w/2,loo,w,color='#F2C14E',edgecolor='#333',lw=0.5,label='leave one out (24 pairs)')
ax.bar(x+w/2,bl,w,color=CERT,edgecolor='#333',lw=0.5,label='blind (3 pairs)')
ax.scatter(x-w/2,mx,marker='_',s=120,color='#333',lw=1.4,zorder=4,label=r'largest LOO error $=\varepsilon_{ij}$')
for i in range(4):
    ax.text(i-w/2,loo[i]+1.2,'%.1f'%loo[i],ha='center',fontsize=6); ax.text(i+w/2,bl[i]+1.2,'%.1f'%bl[i],ha='center',fontsize=6)
    ax.text(i-w/2,mx[i]+1.5,'%.1f'%mx[i],ha='center',fontsize=5.6,color='#555')
ax.set_xticks(x); ax.set_xticklabels(el); ax.set_ylabel('mean absolute error (meV)'); ax.set_ylim(0,78); ax.tick_params(axis='x',top=False,length=0)
ax.legend(loc='upper left',fontsize=6.2,handlelength=1.2)
ax.text(-0.16,1.03,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
ax=axs[1]
rel=[100*a/b for a,b in zip(loo,span)]
ax.bar(x,rel,0.55,color=[PEN,'#7E6BA8',TET,TDDFT],edgecolor='#333',lw=0.5)
for i,v in enumerate(rel): ax.text(i,v+0.06,'%.1f\\%%'%v,ha='center',fontsize=6.3)
ax.set_xticks(x); ax.set_xticklabels(el); ax.set_ylabel(r'LOO MAE / training range (\%)'); ax.set_ylim(0,3.4); ax.tick_params(axis='x',top=False,length=0)
ax.text(-0.22,1.03,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig6_parity')
# ---------------- Fig 7: selection from Table select
import json
RB=json.load(open('/home/user/work/rebuild/blend_rebuild.json'))['selection']
n=[0,20,40,80]
rows={'certificate':(RB['cert']['curve'],CERT,'o','-'),'centre-of-mass distance':(RB['com']['curve'],COM,'s',(0,(1.5,1))),
      'nearest-atom distance':(RB['atom']['curve'],NEAR,'D',(0,(4,1.5))),'random (50 orders)':(RB['random']['curve'],'#999','^','-')}
fig,axs=plt.subplots(1,2,figsize=(SC1,2.75),gridspec_kw=dict(width_ratios=[1.6,1],wspace=0.38))
ax=axs[0]
for lab,(v,c,m,ls) in rows.items(): ax.plot(range(len(v)),v,marker=m,markevery=n,color=c,ls=ls,lw=1.3,ms=4.5,mfc=c if lab=='certificate' else 'white',label=lab)
for thr,k in [(100,RB['cert']['cross']['100']),(60,RB['cert']['cross']['60']),(40,RB['cert']['cross']['40'])]:
    ax.axhline(thr,color='#BBB',lw=0.5,ls=':'); ax.plot([k,k],[0,thr],color=CERT,lw=0.6,ls=':')
    ax.text(k-1.0,thr-22,'%d'%k,color=CERT,fontsize=6.3,ha='right')
ax.set_xlabel('predicted pairs recomputed by TDDFT, $n$'); ax.set_ylabel(r'worst-case bound on $E_1$--$E_3$ (meV)')
ax.set_xlim(-2,82); ax.set_ylim(0,165); ax.set_xticks([0,20,40,60,80]); ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.02),ncol=2,fontsize=6.2,handlelength=2.2,frameon=False,borderaxespad=0)
ax.text(-0.15,1.13,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
ax=axs[1]
v=[RB['n90']['cert'],RB['n90']['com'],RB['n90']['atom']]; ax.bar(range(3),v,0.6,color=[CERT,COM,NEAR])
for i,y in enumerate(v): ax.text(i,y+6,str(y),ha='center',fontsize=6.5)
ax.set_xticks(range(3)); ax.set_xticklabels(['certificate','centre\nof mass','nearest\natom'],fontsize=6.5); ax.tick_params(axis='x',top=False,length=0)
ax.set_ylabel(r'pairs for 90\% of the uncertainty'); ax.set_ylim(0,300)
ax.text(-0.3,1.13,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig7_curve')
# ---------------- Fig 8: network refinement + ranking (Tables network, tetra)
fig,axs=plt.subplots(1,3,figsize=(SC1,2.4),gridspec_kw=dict(width_ratios=[1.4,1.35,0.75],wspace=0.5))
ax=axs[0]; k=np.arange(7)
cert=[17.83,12.29,7.30,4.15,2.78,1.81,0.97]; near=[17.83,14.46,11.58,7.95,3.78,1.68,0.97]
ax.plot(k,near,'D-',color=NEAR,mfc='white',ms=4,label='nearest-atom distance'); ax.plot(k,cert,'o-',color=CERT,ms=4.5,label='certificate')
ax.fill_between(k,cert,near,where=np.array(near)>=np.array(cert),color=CERT,alpha=0.08,lw=0)
ax.text(1.75,6.6,r'7.30',fontsize=6.3,color=CERT,ha='right'); ax.annotate(r'11.58',xy=(2,11.58),xytext=(2.25,12.3),fontsize=6.3,color=NEAR)
ax.set_xlabel(r'pair blocks replaced per tetramer, $k$'); ax.set_ylabel('mean lowest-3 error (meV)'); ax.set_xticks(k); ax.set_ylim(0,21)
ax.legend(loc='upper right',fontsize=6.2)
ax.text(-0.2,1.03,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
ax=axs[1]
labs=['cert.\n(distance)','cert.\n(per type)','distance']; a=[0.71,0.65,0.61]; wv=[0.63,0.57,0.53]; x=np.arange(3)
ax.bar(x-0.18,a,0.36,color=[CERT,'#D9786E',NEAR],label='all pairs'); ax.bar(x+0.18,wv,0.36,color=[CERT,'#D9786E',NEAR],alpha=0.5,hatch='///',edgecolor='white',label='within tetramer')
for i in range(3): ax.text(i-0.18,a[i]+0.02,'%.2f'%a[i],ha='center',fontsize=5.5); ax.text(i+0.18,wv[i]+0.02,'%.2f'%wv[i],ha='center',fontsize=5.5)
ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=6); ax.tick_params(axis='x',top=False,length=0); ax.set_ylim(0,0.95); ax.set_ylabel(r'Spearman $\rho$ with true effect')
ax.legend(loc='upper right',fontsize=5.8,handlelength=1,frameon=False)
ax.text(-0.33,1.03,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
ax=axs[2]
ax.bar([0,1],[41,17],0.6,color=[CERT,RAND]); [ax.text(i,v+1.2,'%d\\%%'%v,ha='center',fontsize=6.5) for i,v in enumerate([41,17])]
ax.set_xticks([0,1]); ax.set_xticklabels(['certificate','random'],fontsize=6.3); ax.tick_params(axis='x',top=False,length=0); ax.set_ylim(0,50)
ax.set_ylabel(r'first pick is the best pair (\%)')
ax.text(-0.45,1.03,r'\textbf{(c)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig8_pairs')
print('ok')
