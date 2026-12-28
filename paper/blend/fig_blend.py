import sys; sys.path.insert(0,'/home/user/work/code')
from style import *; from render import *
from load import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D
TRAINp=[k for k in blocks if k not in BLIND]
fig=plt.figure(figsize=(SC1,2.75))
gs=fig.add_gridspec(1,3,width_ratios=[2.3,0.8,1.2],wspace=0.32)
ax=fig.add_subplot(gs[0])
R=rot(-15,-14)
ms=[dict(C=m['C'],H=m['H'],color=PEN if m['n_rings']==5 else TET) for m in mols]
draw(ax,ms,R,rC=0.42,rH=0.2,lw=0.5,hyd=False)
cen={m['id']:(m['C']@R.T).mean(0) for m in mols}
for k in TRAINp+BLIND:
    a,b=cen[k[0]],cen[k[1]]; c=TDDFT if k not in BLIND else CERT
    ax.plot([a[0],b[0]],[a[1],b[1]],color='white',lw=3.6,solid_capstyle='round',zorder=5)
    ax.plot([a[0],b[0]],[a[1],b[1]],color=c,lw=2.2,solid_capstyle='round',zorder=6)
i,j=97,98
ax.annotate(r'\textbf{(b)}',xy=((cen[i][0]+cen[j][0])/2,(cen[i][1]+cen[j][1])/2),xytext=(12,-14),textcoords='offset points',fontsize=7,arrowprops=dict(arrowstyle='-',lw=0.6,color='k'),zorder=7)
h=[Line2D([],[],marker='o',ls='',mfc=PEN,mec='none',ms=5,label='pentacene (70)'),
   Line2D([],[],marker='o',ls='',mfc=TET,mec='none',ms=5,label='tetracene (30)'),
   Line2D([],[],color=TDDFT,lw=2.2,label='training pairs (24)'),
   Line2D([],[],color=CERT,lw=2.2,label='blind pairs (3)')]
ax.legend(handles=h,loc='upper center',bbox_to_anchor=(0.5,0.02),ncol=4,handletextpad=0.3,columnspacing=0.9,handlelength=1.4)
ax.text(0.0,1.0,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9,va='top')
axb=fig.add_subplot(gs[1])
mi,mj=mols[i],mols[j]; c0=(mi['C'].mean(0)+mj['C'].mean(0))/2
Rb=rot(-15,-40)
draw(axb,[dict(C=mi['C']-c0,H=mi['H']-c0,color=PEN),dict(C=mj['C']-c0,H=mj['H']-c0,color=PEN)],Rb,rC=0.42,rH=0.24,lw=1.0)
p=pidx[(i,j)]
axb.text(0.5,-0.02,f'pair {i}--{j}\nnearest atom {p["dall"]:.2f} '+r'\AA'+f'\ncentre of mass {p["dcom"]:.2f} '+r'\AA',transform=axb.transAxes,ha='center',va='top',fontsize=6)
axb.text(0.0,1.0,r'\textbf{(b)}',transform=axb.transAxes,fontsize=9,va='top')
axd=fig.add_subplot(gs[2])
cols={'PP':PEN,'PT':'#8C6BB1','TT':TET}
names={'PP':'P--P','PT':'P--T','TT':'T--T'}
bins=np.arange(2.0,5.61,0.15); bottom=np.zeros(len(bins)-1)
for t in ['PP','PT','TT']:
    d=np.array([q['dall'] for q in pairs if kind(q)==t])
    hgt,_=np.histogram(d,bins); axd.bar(bins[:-1],hgt,width=0.15,align='edge',bottom=bottom,color=cols[t],edgecolor='white',lw=0.3,label=f'{names[t]} ({len(d)})'); bottom+=hgt
tr=[pidx[k]['dall'] for k in TRAINp]; bl=[pidx[k]['dall'] for k in BLIND]
for x in tr: axd.plot([x,x],[-9,-3],color=TDDFT,lw=0.9)
for x in bl: axd.plot([x,x],[-9,-3],color=CERT,lw=0.9)
axd.text(2.72,-6,'TDDFT',ha='left',va='center',fontsize=6,color=TDDFT)
axd.axhline(0,color='k',lw=0.5)
axd.set_ylim(-11,96); axd.set_yticks([0,20,40,60,80]); axd.set_xlim(2.0,5.6)
axd.set_xlabel(r'nearest-atom distance (\AA)'); axd.set_ylabel('pairs')
axd.legend(loc='upper right',handlelength=1)
axd.text(-0.36,1.0,r'\textbf{(c)}',transform=axd.transAxes,fontsize=9,va='top')
save(fig,'fig_blend')
