import sys, json, pickle, numpy as np; sys.path.insert(0,'/home/user/figs')
from style import *
import matplotlib.pyplot as plt
LC=json.load(open('lcurve2.json')); ks=[12,24,50,100,200]
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb')); F=pickle.load(open('desc2.pkl','rb'))
J=G['Jg']; n=len(J)
S1=np.array([f['S_hh']*f['S_ll'] for f in D]); S2=np.array([f['S_hl']*f['S_lh'] for f in D]); X=np.c_[F['JT'],F['dJ'],S1,S2]
r0=json.load(open('run_new_12_0.json')); Jh=X@np.array(r0['coef'])
fig,axs=plt.subplots(1,3,figsize=(SC1,2.35),gridspec_kw=dict(wspace=0.45))
ax=axs[0]
for name,col,lab in (('old (scaled Jc)',NEAR,'Mulliken'),('new',CERT,'TrESP + shape')):
    for strat,ls in (('random',(0,(3,1.5))),('fps','-')):
        m=[np.median(np.array(LC[f'{name}|{strat}|{k}'])[:,0]) for k in ks]
        ax.plot(ks,m,color=col,ls=ls,marker='o',ms=2.5,label=f'{lab}, {"random" if strat=="random" else "spread"}')
import matplotlib.ticker as mt
ax.set_xscale('log'); ax.set_yscale('log'); ax.xaxis.set_minor_formatter(mt.NullFormatter()); ax.yaxis.set_minor_formatter(mt.NullFormatter()); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.set_ylim(0.3,300); ax.set_yticks([0.5,1,2,5,10]); ax.set_yticklabels(['0.5','1','2','5','10'])
ax.set_xlabel('TDDFT training pairs'); ax.set_ylabel('coupling error, 4\\,927 pairs (meV)'); ax.legend(fontsize=5.2,loc='upper right',handlelength=1.6,borderaxespad=0.4)
ax.text(-0.27,1.03,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9)
ax=axs[1]; te=np.setdiff1d(np.arange(n),[])
ax.scatter(J,Jh,s=2,color=CERT,alpha=0.4,lw=0,rasterized=True); lim=120; ax.plot([-lim,lim],[-lim,lim],color='#333',lw=0.7)
ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.set_xlabel('TDDFT coupling (meV)'); ax.set_ylabel('rebuilt from 12 pairs (meV)')
ax.text(0.05,0.95,'MAE %.2f meV\n$r$ = %.4f'%(np.mean(np.abs(Jh-J)),np.corrcoef(Jh,J)[0,1]),transform=ax.transAxes,va='top',fontsize=6.2)
ax.text(-0.27,1.03,r'\textbf{(b)}',transform=ax.transAxes,fontsize=9)
ax=axs[2]; nn=np.arange(101)
ax.plot(nn,[max(x[1]) for x in r0['cert']],color=CERT,ls=(0,(3,1.5)),lw=1.2,label='certified bound')
ax.plot(nn,[max(x[0]) for x in r0['cert']],color=CERT,lw=1.6,label='true error, CEPS')
ax.plot(nn,[max(x[0]) for x in r0['atom']],color=NEAR,ls=(0,(4,1.5)),lw=1.1,label='true error, atom')
ax.plot(nn,[max(x[0]) for x in r0['com']],color=COM,ls=(0,(1,1)),lw=1.1,label='true error, COM')
ax.plot(nn,np.mean([[max(x[0]) for x in r] for r in r0['random']],0),color='#999',lw=1.0,label='true error, random')
ax.set_yscale('log'); ax.set_ylim(0.01,500); ax.set_xlim(0,100); ax.set_xlabel('pairs recomputed, $n$'); ax.set_ylabel(r'worst of $E_1$--$E_3$ (meV)')
ax.legend(fontsize=5.2,loc='upper right',handlelength=1.6,borderaxespad=0.4); ax.text(-0.27,1.03,r'\textbf{(c)}',transform=ax.transAxes,fontsize=9)
fig.canvas.draw()
for ax in axs:
    lg=ax.get_legend()
    if lg is None: continue
    lb=lg.get_window_extent(); ab=ax.get_window_extent()
    print('legend inside:', lb.x0>=ab.x0+1 and lb.x1<=ab.x1-1 and lb.y0>=ab.y0+1 and lb.y1<=ab.y1-1, round(lb.x0-ab.x0,1), round(ab.x1-lb.x1,1), round(ab.y1-lb.y1,1))
save(fig,'fig13_rebuild')
