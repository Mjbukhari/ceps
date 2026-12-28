import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
from models import *
import matplotlib.pyplot as plt, numpy as np
def collect(fns,scale=1.0):
    L=[];B=[]
    for fn in fns:
        for k in TRAIN:
            tr=[t for t in TRAIN if t!=k]; pr,_=fit_predict(fn,tr,[k])
            L+=[(p,blocks[k]['H'][ij]*HA*1000) for (_,ij,p) in pr]
        pr,_=fit_predict(fn,TRAIN,BLIND); B+=[(p,blocks[k]['H'][ij]*HA*1000) for (k,ij,p) in pr]
    return np.array(L)*scale,np.array(B)*scale
sets=[(r'coupling $J$','meV',[rows_J],1),
      (r'LE--CT $V^{e}$, $V^{h}$','meV',[lambda k,w=w: rows_LECT(k,w) for w in ['eA','hA','hB','eB']],1),
      (r'CT energy $E_{\rm CT}$','eV',[rows_CT],1e-3),
      (r'site energy $\varepsilon$','eV',[rows_site],1e-3)]
fig,axs=plt.subplots(1,4,figsize=(SC1,1.95),gridspec_kw=dict(wspace=0.5))
out={}
for ax,(t,u,fns,sc),lab in zip(axs,sets,'abcd'):
    L,B=collect(fns,sc)
    lo=min(L.min(),B.min()); hi=max(L.max(),B.max()); pad=0.06*(hi-lo); lim=[lo-pad,hi+pad]
    ax.plot(lim,lim,'--',color='#6E5A9E',lw=0.8,zorder=1)
    ax.scatter(L[:,0],L[:,1],s=12,color='#F2C14E',edgecolor='#333',lw=0.4,zorder=3,label='leave one out')
    ax.scatter(B[:,0],B[:,1],s=16,marker='D',color=CERT,edgecolor='#333',lw=0.4,zorder=4,label='blind pairs')
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    mae=np.abs(L[:,0]-L[:,1]).mean()/sc; r2=np.corrcoef(L[:,0],L[:,1])[0,1]**2
    out[t]=(mae,np.abs(B[:,0]-B[:,1]).mean()/sc,r2)
    ax.text(0.96,0.05,r'MAE %.1f meV'%mae+'\n'+r'$r^2 = %.2f$'%r2,transform=ax.transAxes,ha='right',va='bottom',fontsize=6,bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='#333',lw=0.5))
    ax.set_title(t,fontsize=7.2,pad=3)
    ax.set_xlabel(f'model ({u})',fontsize=7); ax.set_ylabel(f'TDDFT ({u})',fontsize=7)
    ax.tick_params(labelsize=6); ax.locator_params(nbins=4)
    ax.text(-0.42,1.12,r'\textbf{(%s)}'%lab,transform=ax.transAxes,fontsize=9)
axs[0].legend(loc='upper left',fontsize=5.8,handletextpad=0.1,borderaxespad=0.2)
save(fig,'fig6_parity')
for k,v in out.items(): print(k,'LOO MAE %.1f blind MAE %.1f r2 %.3f'%v)
