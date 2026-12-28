import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
import matplotlib.pyplot as plt, numpy as np
d=np.load('/tmp/net_cert.npz')
# ---------- Fig 8: which pairs matter (Cignoni Fig 9 style strips)
fig,axs=plt.subplots(1,2,figsize=(SC1,2.3),gridspec_kw=dict(width_ratios=[2.2,1],wspace=0.32))
ax=axs[0]; rng=np.random.default_rng(1)
for k in range(5):
    for off,arr,c,lab in [(-0.18,d['CN'][k],NEAR,'nearest-atom distance'),(0.18,d['CC'][k],CERT,'certificate')]:
        x=k+off+rng.uniform(-0.11,0.11,len(arr))
        ax.scatter(x,arr,s=3,color=c,alpha=0.35,lw=0,rasterized=True,label=lab if k==0 else None)
        ax.plot([k+off-0.15,k+off+0.15],[arr.mean()]*2,color='k',lw=1.2)
        ax.text(k+off,63,'%.1f'%arr.mean(),ha='center',fontsize=6,color=c)
ax.set_xticks(range(5)); ax.set_xlabel(r'pair blocks replaced per tetramer, $k$'); ax.set_ylabel(r'lowest-3 error (meV)')
ax.set_ylim(0,60); ax.legend(loc='upper right',markerscale=3,handletextpad=0.2,bbox_to_anchor=(1,0.93))

ax.text(-0.13,1.03,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
ax=axs[1]
vals=[d['rho'][4]*100,d['rho'][5]*100,100/6]; labs=['certificate','nearest\natom','random']
ax.bar(range(3),vals,color=[CERT,NEAR,RAND],width=0.6)
for i,v in enumerate(vals): ax.text(i,v+1,'%.0f\\%%'%v,ha='center',fontsize=6.5)
ax.set_xticks(range(3)); ax.set_xticklabels(labs,fontsize=6.5); ax.set_ylabel(r'first pick is the best pair (\%)'); ax.set_ylim(0,40)
ax.tick_params(axis='x',length=0,top=False)
ax.text(-0.35,1.03,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig8_pairs')
# ---------- Fig 9: per-state errors (Ren Fig 4 style violins)
sets=[('perylene','dimer','oPrDim'),('perylene','trimer','oPrTri'),('perylene','tetramer','oPrTet'),('tetracene','dimer','oTtDim'),('tetracene','trimer','oTtTri')]
fig,axs=plt.subplots(1,6,figsize=(SC1,2.2),sharey=True,gridspec_kw=dict(wspace=0.06))
def violins(ax,E,title,col):
    parts=ax.violinplot([E[:,i] for i in range(4)],positions=range(4),widths=0.8,showextrema=False)
    for b in parts['bodies']: b.set_facecolor(col); b.set_edgecolor('none'); b.set_alpha(0.45)
    for i in range(4):
        m=np.abs(E[:,i]).mean(); ax.plot([i-0.25,i+0.25],[np.median(E[:,i])]*2,color='k',lw=0.8)
        ax.text(i,112,'%.0f'%m,ha='center',fontsize=5.8,color='#222')
    ax.axhline(0,color='#999',lw=0.5); ax.set_xticks(range(4)); ax.set_xticklabels([r'$E_%d$'%(i+1) for i in range(4)],fontsize=6.5)
    ax.set_title(title,fontsize=6.8,pad=4); ax.tick_params(top=False)
for ax,(mol,size,f) in zip(axs,sets):
    z=np.load(f'/tmp/{f}_parsed.npz'); E=np.linalg.eigvalsh(z['P'])[:,:4]-np.linalg.eigvalsh(z['T'])[:,:4]
    violins(ax,E,f'{mol}\n{size}',PER if mol=='perylene' else TET)
violins(axs[5],d['err2'],'perylene tetramer\n2 pairs replaced',CERT)
axs[0].set_ylim(-75,128); axs[0].set_ylabel(r'network $-$ reference (meV)')
save(fig,'fig9_network')
print('done')
