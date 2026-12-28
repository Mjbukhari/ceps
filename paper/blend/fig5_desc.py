import sys; sys.path.insert(0,'/home/user/work/code')
from style import *; from render import *
from models import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D
KC={'PP':PEN,'PT':'#7E6BA8','TT':TET}; KM={'PP':'o','PT':'s','TT':'^'}
KN={'PP':'P--P','PT':'P--T','TT':'T--T'}
ks=sorted(blocks)
fig,axs=plt.subplots(1,3,figsize=(SC1,2.35),gridspec_kw=dict(wspace=0.42))
# (a) LE-CT vs overlap
ax=axs[0]
xs=[];ys=[]
for k in ks:
    f=F[k]; H=blocks[k]['H']*HA*1000; t=kind(pidx[k])
    for (ij,S,tp) in [((0,4),f['Sll'],'e'),((2,5),f['Sll'],'e'),((0,5),f['Shh'],'h'),((2,4),f['Shh'],'h')]:
        x=abs(S); y=abs(H[ij]); xs.append(x); ys.append(y)
        ax.scatter(x,y,s=14,marker=KM[t],facecolor=KC[t] if tp=='e' else 'white',edgecolor=KC[t],lw=0.7,zorder=3)
xs=np.array(xs);ys=np.array(ys); m=(xs>1e-4)
c=np.exp(np.mean(np.log(ys[m])-np.log(xs[m])))
xx=np.logspace(-5,-1.2,10); ax.plot(xx,c*xx,'--',color='#444',lw=0.7,zorder=1)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'frontier overlap $|S_{ll}|$, $|S_{hh}|$'); ax.set_ylabel(r'LE--CT coupling $|V|$ (meV)')
ax.legend(handles=[Line2D([],[],marker='o',ls='',mfc='#777',mec='#777',ms=4,label=r'electron, $V^{e}$'),Line2D([],[],marker='o',ls='',mfc='white',mec='#777',ms=4,label=r'hole, $V^{h}$')],loc='upper left',handletextpad=0.2)
ax.text(-0.3,1.04,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
# inset structure of pair 7-8
ins=ax.inset_axes([0.55,0.04,0.45,0.42])
i,j=7,8; mi,mj=mols[i],mols[j]; c0=(mi['C'].mean(0)+mj['C'].mean(0))/2
draw(ins,[dict(C=mi['C']-c0,H=mi['H']-c0,color=PEN),dict(C=mj['C']-c0,H=mj['H']-c0,color=PEN)],rot(-15,-40)@np.array([[0,0,1],[0,1,0],[-1,0,0]]),rC=0.5,rH=0.28,lw=0.7)
# (b) J vs Jc
ax=axs[1]
for k in ks:
    f=F[k]; H=blocks[k]['H']*HA*1000; t=kind(pidx[k])
    ax.scatter(f['Jc'],H[0,2],s=16,marker=KM[t],color=KC[t],edgecolor='white',lw=0.3,zorder=3)
xj=np.array([F[k]['Jc'] for k in ks]); yj=np.array([blocks[k]['H'][0,2]*HA*1000 for k in ks]); sl=(xj@yj)/(xj@xj)
lim=np.array([-25,25]); ax.plot(lim,sl*lim,'--',color='#444',lw=0.7); ax.set_xlim(-25,25); ax.set_ylim(-45,35)
ax.text(0.97,0.05,r'$J \approx %.2f\,J^{c}$'%sl,transform=ax.transAxes,ha='right',fontsize=7)
ax.set_xlabel(r'transition-charge coupling $J^{c}$ (meV)'); ax.set_ylabel(r'TDDFT coupling $J$ (meV)')
ax.legend(handles=[Line2D([],[],marker=KM[t],ls='',mfc=KC[t],mec='white',ms=5,label=KN[t]) for t in ['PP','PT','TT']],loc='upper left',handletextpad=0.2)
ax.text(-0.3,1.04,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
# (c) CT energy vs Vq
ax=axs[2]
for k in ks:
    f=F[k]; H=blocks[k]['H']*HA*1000; t=kind(pidx[k])
    x=[f['Vq_AB'],f['Vq_BA']]; y=[H[4,4]/1000,H[5,5]/1000]
    ax.plot(x,y,color='#BBBBBB',lw=0.5,zorder=1)
    ax.scatter(x,y,s=16,marker=KM[t],color=KC[t],edgecolor='white',lw=0.3,zorder=3)
pass
ax.set_xlabel(r'charge--quadrupole energy $V_q$ (meV)'); ax.set_ylabel(r'TDDFT CT energy $E_{\rm CT}$ (eV)')
ax.text(-0.3,1.04,r'\textbf{(c)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig5_descriptors')
print('slope c',c)
