import sys; sys.path.insert(0,'/home/user/work/code')
from style import *; from render import *
from load import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle
d=np.load('/tmp/cert_blend.npz')
fig=plt.figure(figsize=(3.25,1.75))   # ACS TOC 3.25 x 1.75 in
ax=fig.add_axes([0.0,0.0,0.62,1.0])
R=rot(-15,-14)
wm=d['wm'].sum(0); wm=wm/wm.max()
ms=[dict(C=m['C'],H=None,color=PEN if m['n_rings']==5 else TET,alpha=0.9) for m in mols]
draw(ax,ms,R,rC=0.42,lw=0.4,hyd=False)
cen={m['id']:(m['C']@R.T).mean(0) for m in mols}
for k in list(blocks):
    a,b=cen[int(k[0])],cen[int(k[1])]
    ax.plot([a[0],b[0]],[a[1],b[1]],color='white',lw=3.0,solid_capstyle='round',zorder=5)
    ax.plot([a[0],b[0]],[a[1],b[1]],color=TDDFT,lw=1.8,solid_capstyle='round',zorder=6)
ax2=fig.add_axes([0.68,0.22,0.3,0.62])
n=[0,20,40,80]
ax2.plot(n,[180,178,164,148],'D-',color=NEAR,lw=1.0,ms=2.5,mfc='white'); ax2.plot(n,[180,73,34,8],'o-',color=CERT,lw=1.4,ms=3)
ax2.set_xlim(-3,83); ax2.set_ylim(0,200); ax2.set_xticks([0,40,80]); ax2.set_yticks([0,100,200])
ax2.tick_params(labelsize=5.5); ax2.set_xlabel('pairs recomputed',fontsize=6,labelpad=1); ax2.set_ylabel('error bar (meV)',fontsize=6,labelpad=1)
ax2.text(30,170,'distance',fontsize=6,color=NEAR); ax2.text(30,50,'CEPS',fontsize=6,color=CERT)
fig.text(0.66,0.93,r'\textbf{Pair selection with CEPS}',fontsize=7.2)
save(fig,'toc')
