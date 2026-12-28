import sys; sys.path.insert(0,'/home/user/work/code')
from style import *; from render import *
from load import *
import matplotlib.pyplot as plt, numpy as np, h5py, json
from matplotlib.lines import Line2D
TRAINp=[k for k in blocks if k not in BLIND]
fig=plt.figure(figsize=(SC1,3.0))
gs=fig.add_gridspec(1,3,width_ratios=[1.85,1.0,1.15],wspace=0.3)
ax=fig.add_subplot(gs[0])
R=rot(-15,-14)
draw(ax,[dict(C=m['C'],H=m['H'],color=PEN if m['n_rings']==5 else TET) for m in mols],R,rC=0.42,lw=0.5,hyd=False)
cen={m['id']:(m['C']@R.T).mean(0) for m in mols}
for k in TRAINp+BLIND:
    a,b=cen[k[0]],cen[k[1]]; c=TDDFT if k not in BLIND else CERT
    ax.plot([a[0],b[0]],[a[1],b[1]],color='white',lw=3.4,solid_capstyle='round',zorder=5)
    ax.plot([a[0],b[0]],[a[1],b[1]],color=c,lw=2.0,solid_capstyle='round',zorder=6)
h=[Line2D([],[],marker='o',ls='',mfc=PEN,mec='none',ms=5,label='pentacene (70)'),Line2D([],[],marker='o',ls='',mfc=TET,mec='none',ms=5,label='tetracene (30)'),
   Line2D([],[],color=TDDFT,lw=2,label='TDDFT training pair (24)'),Line2D([],[],color=CERT,lw=2,label='TDDFT blind pair (3)')]
ax.legend(handles=h,loc='upper center',bbox_to_anchor=(0.5,0.04),ncol=2,handletextpad=0.3,columnspacing=0.8,fontsize=6.5)
ax.text(0.0,1.0,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9,va='top')

# (b) closest PP and closest PT contacts with distance arrows
gsb=gs[1].subgridspec(2,1,hspace=0.25)
for row,t in enumerate(['PP','PT']):
    axb=fig.add_subplot(gsb[row])
    p=min([q for q in pairs if kind(q)==t],key=lambda q:q['dall'])
    mi,mj=mols[p['i']],mols[p['j']]
    Ai=np.vstack([mi['C'],mi['H']]); Aj=np.vstack([mj['C'],mj['H']])
    D=np.linalg.norm(Ai[:,None]-Aj[None],axis=2); ia,ja=np.unravel_index(D.argmin(),D.shape)
    c0=(Ai.mean(0)+Aj.mean(0))/2; Rb=rot(-15,-14)@np.array([[1,0,0],[0,0,-1],[0,1,0]])
    col=lambda m: PEN if m['n_rings']==5 else TET
    draw(axb,[dict(C=mi['C']-c0,H=mi['H']-c0,color=col(mi)),dict(C=mj['C']-c0,H=mj['H']-c0,color=col(mj))],Rb,rC=0.4,rH=0.24,lw=0.8)
    pa=(Ai[ia]-c0)@Rb.T; pb=(Aj[ja]-c0)@Rb.T; ca=(mi['C'].mean(0)-c0)@Rb.T; cb=(mj['C'].mean(0)-c0)@Rb.T
    axb.annotate('',xy=pb[:2],xytext=pa[:2],arrowprops=dict(arrowstyle='<->',color=CERT,lw=0.9,shrinkA=0,shrinkB=0),zorder=10)
    axb.plot([ca[0],cb[0]],[ca[1],cb[1]],color='#333',lw=0.8,ls=(0,(2,1.5)),zorder=10)
    axb.text(1.02,0.62,r'$d_{\rm atom}=%.2f$\,\AA'%p['dall'],transform=axb.transAxes,fontsize=6.3,color=CERT,va='center')
    axb.text(1.02,0.40,r'$d_{\rm COM}=%.2f$\,\AA'%p['dcom'],transform=axb.transAxes,fontsize=6.3,color='#333',va='center')
    axb.text(1.02,0.82,{'PP':'P--P','PT':'P--T'}[t]+' %d--%d'%(p['i'],p['j']),transform=axb.transAxes,fontsize=6.5,va='center')
    if row==0: axb.text(-0.05,1.0,r'\textbf{(b)}',transform=axb.transAxes,fontsize=9,va='top')
# (c) perylene tetramer
axc=fig.add_subplot(gs[2])
hh=h5py.File('/tmp/oos/oos-perylene/oPrTet.h5','r'); X=hh['coordinates'][:]*10
tj=json.loads(hh['topology'][0].decode()); el=np.array([a['element'] for ch in tj['chains'] for r in ch['residues'] for a in r['atoms']])
Xc=X[294]; ms=[]
for m in range(4):
    Y=Xc[m*32:(m+1)*32]; e=el[m*32:(m+1)*32]; ms.append(dict(C=Y[e=='C'],H=Y[e=='H'],color=PER))
cm=np.array([m['C'].mean(0) for m in ms]); cen0=cm.mean(0)
for m in ms: m['C']=m['C']-cen0; m['H']=m['H']-cen0
st=np.linalg.svd(cm-cm.mean(0))[2][0]; lx=np.linalg.svd(ms[0]['C']-ms[0]['C'].mean(0))[2][0]; lx=lx-st*(lx@st); lx/=np.linalg.norm(lx)
B=np.array([np.cross(lx,st),st,lx]); Rm=rot(0,-12)@B
if ((cm[3]-cm[0])@st)<0: Rm=np.diag([1,-1,1])@Rm
draw(axc,ms,Rm,rC=0.4,rH=0.22,lw=0.7)
P2=[(m['C']@Rm.T).mean(0) for m in ms]
for m in range(4): axc.text(P2[m][0]+5.0,P2[m][1],str(m+1),fontsize=7,va='center',ha='center')
xs=min(((m['C']@Rm.T)[:,0]).min() for m in ms)-1.0
for (a_,b_),dx,c in [((0,1),0,COM),((1,2),0,COM),((2,3),0,COM),((0,2),-1.3,TET),((1,3),-2.6,TET),((0,3),-3.9,NEAR)]:
    axc.annotate('',xy=(xs+dx,P2[b_][1]),xytext=(xs+dx,P2[a_][1]),arrowprops=dict(arrowstyle='<->',color=c,lw=0.8,shrinkA=1,shrinkB=1))
xl=axc.get_xlim(); axc.set_xlim(xs-4.8,xl[1])
axc.text(0.5,-0.02,'six pairs per tetramer:\nneighbours (green), next (amber),\nends (grey)',transform=axc.transAxes,ha='center',va='top',fontsize=6)
axc.text(0.0,1.0,r'\textbf{(c)}',transform=axc.transAxes,fontsize=9,va='top')
save(fig,'fig4_systems')
