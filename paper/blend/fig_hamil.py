import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
from load import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import ListedColormap
fig=plt.figure(figsize=(SC1,3.05))
gs=fig.add_gridspec(1,2,width_ratios=[1.3,1],wspace=0.28)
# (a) pair block with element types
ax=fig.add_subplot(gs[0])
lab=[r'LE$_{A1}$',r'LE$_{A2}$',r'LE$_{B1}$',r'LE$_{B2}$',r'CT$_{A^+B^-}$',r'CT$_{A^-B^+}$']
C_SITE='#F6D27A'; C_INTRA='#EDEDED'; C_J='#9EC5E8'; C_LECT='#F4A9A0'; C_CT='#C7B3E5'; C_CTCT='#D8D8D8'
sym=[[None]*6 for _ in range(6)]; col=[[None]*6 for _ in range(6)]
for r in range(6):
    for c in range(6):
        if r==c and r<4: sym[r][c]=r'$\varepsilon_{%s}$'%['A1','A2','B1','B2'][r]; col[r][c]=C_SITE
        elif r<4 and c<4 and (r<2)==(c<2): sym[r][c]=r'$\delta$'; col[r][c]='#FBE7B5'
        elif r<4 and c<4: sym[r][c]=r'$J$'; col[r][c]=C_J
        elif (r<4)!=(c<4): 
            le=min(r,c); ct=max(r,c)
            # LE on A couples to A+B- via electron transfer from A* LUMO to B (LUMO overlap), etc
            sym[r][c]=r'$V^{e}$' if ((le<2)==(ct==4)) else r'$V^{h}$'; col[r][c]=C_LECT
        elif r==c: sym[r][c]=r'$E_{\rm CT}$'; col[r][c]=C_CT
        else: sym[r][c]=r'$V_{\rm CT}$'; col[r][c]=C_CTCT
for r in range(6):
    for c in range(6):
        ax.add_patch(Rectangle((c,5-r),0.96,0.96,facecolor=col[r][c],edgecolor='white',lw=0.6))
        ax.text(c+0.48,5-r+0.48,sym[r][c],ha='center',va='center',fontsize=(6.3 if 'CT' in sym[r][c] else 7.5),color='#333')
for k,l in enumerate(lab):
    ax.text(-0.12,5-k+0.48,l,ha='right',va='center',fontsize=6.8)
    ax.text(k+0.48,6.1,l,ha='left',va='bottom',fontsize=6.8,rotation=45)
ax.add_patch(Rectangle((-0.04,1.96),4.04,4.08,fill=False,lw=1.0,ec=PEN))
ax.add_patch(Rectangle((3.96,-0.04),2.08,2.04,fill=False,lw=1.0,ec=CERT))

ax.set_xlim(-1.9,6.2); ax.set_ylim(-2.4,7.6); ax.set_aspect('equal'); ax.axis('off')
items=[(C_SITE,r'site energies $\varepsilon$, mixing $\delta$',r'molecule type, neighbour terms'),
       (C_J,r'excitonic coupling $J$',r'transition charges $J^{c}$'),
       (C_LECT,r'LE--CT couplings $V^{e}$, $V^{h}$',r'frontier overlaps $S_{ll}$, $S_{hh}$'),
       (C_CT,r'CT energies $E_{\rm CT}$',r'$V_{he}$ and charge--quadrupole $V_q$'),
       (C_CTCT,r'CT--CT coupling $V_{\rm CT}$',r'$S_{hh}S_{ll}$')]
for k,(c,t,d) in enumerate(items):
    yy=-0.95-k*0.52
    ax.add_patch(Rectangle((-1.8,yy-0.19),0.38,0.38,facecolor=c,edgecolor='none'))
    ax.text(-1.25,yy,t,va='center',fontsize=6)
    ax.text(4.75,yy,r'$\leftarrow$ '+d,va='center',fontsize=6,color='#555')
ax.text(-1.8,-0.5,r'\textbf{element}',fontsize=6,va='center'); ax.text(4.75,-0.5,r'\textbf{descriptor in the cheap model}',fontsize=6,va='center')
ax.set_ylim(-3.8,7.6); ax.set_xlim(-1.9,9.6)
ax.text(-1.9,7.6,r'\textbf{(a)}',fontsize=9,va='top')
# (b) film Hamiltonian by source
axb=fig.add_subplot(gs[1])
nm=len(mols); nLE=2*nm; npairs=len(pairs); N=nLE+2*npairs
M=np.zeros((N,N),dtype=int)   # 0 zero,1 site,2 model,3 tddft
for m in range(nm):
    M[2*m:2*m+2,2*m:2*m+2]=1
for k,p in enumerate(pairs):
    i,j=p['i'],p['j']; src=3 if (i,j) in blocks else 2
    idx=[2*i,2*i+1,2*j,2*j+1,nLE+2*k,nLE+2*k+1]
    for a in idx:
        for b in idx:
            if not (a//2==b//2 and a<nLE and b<nLE): M[a,b]=src
cm=ListedColormap(['white',C_SITE,MODEL,TDDFT])
# draw as scatter of nonzero for crispness
for v,c,s in [(2,MODEL,0.5),(1,'#E0A800',0.8),(3,TDDFT,2.2)]:
    r,cc=np.where(M==v); axb.scatter(cc,r,s=s,c=c,marker='s',lw=0,rasterized=True)
axb.set_xlim(-5,N+5); axb.set_ylim(N+5,-5); axb.set_aspect('equal')
axb.axhline(nLE-0.5,color='k',lw=0.5,ls=(0,(3,2))); axb.axvline(nLE-0.5,color='k',lw=0.5,ls=(0,(3,2)))
axb.set_xticks([0,nLE,N]); axb.set_yticks([0,nLE,N]); axb.tick_params(labelsize=6.5)
axb.text(nLE/2,-18,'LE (200)',ha='center',fontsize=6.5); axb.text(nLE+(N-nLE)/2,-18,'CT (682)',ha='center',fontsize=6.5)
from matplotlib.lines import Line2D
nT=sum(1 for p in pairs if (p['i'],p['j']) in blocks)
h=[Line2D([],[],marker='s',ls='',mfc='#E0A800',mec='none',ms=5,label='monomer site energies (100)'),
   Line2D([],[],marker='s',ls='',mfc=TDDFT,mec='none',ms=5,label=f'TDDFT pair blocks ({nT})'),
   Line2D([],[],marker='s',ls='',mfc=MODEL,mec='none',ms=5,label=f'model pair blocks ({npairs-nT})')]
axb.legend(handles=h,loc='upper center',bbox_to_anchor=(0.5,-0.06),ncol=1,handletextpad=0.2,fontsize=6.5)
nnz=(M>0).sum()
axb.text(0.98,0.02,f'{N}$\\times${N}\n{nnz/N**2*100:.1f}\\% non-zero',transform=axb.transAxes,ha='right',va='bottom',fontsize=6)
axb.text(-0.17,1.08,r'\textbf{(b)}',transform=axb.transAxes,fontsize=9,va='top')
save(fig,'fig_hamiltonian')
print(N,nT,nnz)
