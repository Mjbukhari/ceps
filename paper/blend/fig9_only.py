import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
import matplotlib.pyplot as plt, numpy as np
d=None
# ---------- Fig 9: per-state errors (Ren Fig 4 style violins)
sets=[('perylene','dimer','oPrDim'),('perylene','trimer','oPrTri'),('perylene','tetramer','oPrTet'),('tetracene','dimer','oTtDim'),('tetracene','trimer','oTtTri')]
fig,axs=plt.subplots(1,5,figsize=(SC1,2.2),sharey=True,gridspec_kw=dict(wspace=0.06))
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
axs[0].set_ylim(-75,128); axs[0].set_ylabel(r'network $-$ reference (meV)')
save(fig,'fig9_network')
print('done')
