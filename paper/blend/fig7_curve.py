import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
import matplotlib.pyplot as plt, numpy as np
d=np.load('/tmp/cert_blend.npz')
n=np.arange(len(d['cert']))
fig,axs=plt.subplots(2,1,figsize=(SC2,3.6),sharex=True,gridspec_kw=dict(hspace=0.08))
ax=axs[0]
ax.fill_between(n,d['rlo'],d['rhi'],color=RAND,alpha=0.35,lw=0)
ax.plot(n,d['rmean'],color='#888',lw=1.0,label='random (50 orders)')
ax.plot(n,d['atom'],color=NEAR,lw=1.2,ls=(0,(4,1.5)),label='nearest-atom distance')
ax.plot(n,d['com'],color=COM,lw=1.2,ls=(0,(1.5,1)),label='centre-of-mass distance')
ax.plot(n,d['cert'],color=CERT,lw=1.6,label='certificate')
for y in (100,40): ax.axhline(y,color='#999',lw=0.5,ls=':')
ax.set_ylabel(r'bound on $E_1$--$E_3$ (meV)'); ax.set_ylim(0,300)
ax.legend(loc='upper right',fontsize=6.3,handlelength=2.2)
ax.text(0.02,0.04,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
# (b) cumulative share of uncertainty
import pickle
ax=axs[1]
for key,c,ls,l in [('cert',CERT,'-','certificate'),('com',COM,(0,(1.5,1)),'centre of mass'),('atom',NEAR,(0,(4,1.5)),'nearest atom')]:
    rem=d[key]; share=1-(rem-rem[-1])/(rem[0]-rem[-1])
    ax.plot(n,100*share,color=c,ls=ls,lw=1.4 if key=='cert' else 1.1)
share=1-(d['rmean']-d['rmean'][-1])/(d['rmean'][0]-d['rmean'][-1]); ax.plot(n,100*share,color='#888',lw=1.0)
ax.axhline(90,color='#999',lw=0.5,ls=':'); ax.text(312,86,r'90\%',ha='right',va='top',fontsize=6.5,color='#777')
ax.set_ylabel(r'bound removed (\%)'); ax.set_xlabel('predicted pairs replaced by TDDFT blocks')
ax.set_ylim(0,102); ax.set_xlim(0,314)
ax.text(0.02,0.86,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig7_curve')
c=d['cert']; print('cert n<100',int(np.argmax(c<100)),'n<40',int(np.argmax(c<40)),'start',c[0])
