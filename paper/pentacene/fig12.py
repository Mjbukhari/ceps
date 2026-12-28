import sys, json, numpy as np; sys.path.insert(0,'/home/user/figs')
from style import *
import matplotlib.pyplot as plt
R=[json.load(open(f'/home/user/pent/run_jc_24_{s}.json')) for s in range(10)]
S=201
def curve(L): return np.array([max(x[0]) for x in L[:S]])
def bnd(L): return np.array([max(x[1]) for x in L[:S]])
CE=np.array([curve(r['cert']) for r in R]); CB=np.array([bnd(r['cert']) for r in R])
AE=np.array([curve(r['atom']) for r in R]); OE=np.array([curve(r['com']) for r in R]); RE=np.array([np.mean([curve(x) for x in r['random']],0) for r in R])
n=np.arange(S)
fig,axs=plt.subplots(1,3,figsize=(SC1,2.35),gridspec_kw=dict(wspace=0.42))
ax=axs[0]
ax.fill_between(n,CE.min(0),CE.max(0),color=CERT,alpha=0.15,lw=0)
ax.plot(n,np.median(CB,0),color=CERT,ls=(0,(3,1.5)),lw=1.2,label='certified bound')
ax.plot(n,np.median(CE,0),color=CERT,lw=1.6,label='true error, certificate')
ax.plot(n,np.median(AE,0),color=NEAR,ls=(0,(4,1.5)),lw=1.1,label='true error, nearest atom')
ax.plot(n,np.median(OE,0),color=COM,ls=(0,(1,1)),lw=1.1,label='true error, COM')
ax.plot(n,np.median(RE,0),color='#999',lw=1.0,label='true error, random')
ax.set_yscale('log'); ax.set_ylim(0.01,2000); ax.set_xlim(0,200); ax.set_xticks([0,50,100,150,200])
ax.set_xlabel('pairs recomputed, $n$'); ax.set_ylabel(r'worst of $E_1$--$E_3$ (meV)')
ax.legend(loc='upper right',fontsize=5.4,handlelength=2.0)
ax.text(-0.27,1.03,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
ax=axs[1]
te=[];tb=[]
for r in R:
    for L in [r['cert'],r['atom'],r['com']]+r['random']:
        for x in L:
            te+=x[0]; tb+=x[1]
te=np.array(te); tb=np.array(tb)
ax.scatter(np.maximum(te,1e-4),tb,s=2,color=CERT,alpha=0.2,lw=0,rasterized=True)
ax.plot([1e-4,300],[1e-4,300],color='#333',lw=0.7); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(1e-3,30); ax.set_ylim(1e-2,1e3)
ax.text(0.03,0.97,r'%s of %s checks:'%(f'{(tb>=te).sum():,}'.replace(',',r'\,'),f'{len(te):,}'.replace(',',r'\,'))+'\n'+r'bound $\ge$ true error',transform=ax.transAxes,ha='left',va='top',fontsize=6.0)
ax.set_xlabel(r'true error $|\Delta_k|$ (meV)'); ax.set_ylabel(r'certified bound $b_k$ (meV)')
ax.text(-0.27,1.03,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
ax=axs[2]
cert_n=[next(i for i,x in enumerate(r['cert']) if max(x[0])<1) for r in R]
F=json.load(open('/home/user/pent/first1meV.json'))
ser=[cert_n,[F[k]['com'] for k in F],[F[k]['atom'] for k in F],[F[k]['random'] for k in F]]
names=['CEPS','COM','atom','random']; vals=[np.median(v) for v in ser]; cols=[CERT,COM,NEAR,RAND]
b=ax.bar(range(4),vals,color=cols,width=0.65)
ax.errorbar(range(4),vals,yerr=[[m-min(v) for m,v in zip(vals,ser)],[max(v)-m for m,v in zip(vals,ser)]],fmt='none',color='#222',capsize=2,lw=0.8)
for i,v in enumerate(vals): ax.text(i,max(ser[i])*1.3,'%d'%v,ha='center',fontsize=6.5)
ax.set_yscale('log'); ax.set_ylim(10,3e4); ax.set_xticks(range(4)); ax.set_xticklabels(names,fontsize=6.3)
ax.set_ylabel('pair calculations to reach 1\\,meV')
ax.text(-0.27,1.03,r'\textbf{(c)}',transform=ax.transAxes,fontsize=9)
save(fig,'fig12_pentacene')
print('checks',(tb>=te).sum(),len(te),'cert n<1meV',cert_n,np.median(cert_n))
