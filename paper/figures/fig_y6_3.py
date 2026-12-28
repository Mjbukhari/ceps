import sys, json; sys.path.insert(0,'/home/user/y6fig')
from nstyle import *
fig,axs=plt.subplots(1,2,figsize=(W2*0.78,2.3),gridspec_kw=dict(wspace=0.42,width_ratios=[1.05,1]))
# a: energy ladder
ax=axs[0]
C=json.load(open('/mnt/project-files/y6-results/ct_rebuild/cert_v5.json'))
E=np.array(C['E'])/1000; B=np.array(C['bound'])/1000
for k,(e,b) in enumerate(zip(E,B)):
    x=0.12+0.07*k
    ax.add_patch(plt.Rectangle((x-0.025,e-b),0.05,2*b,color=BLUE,alpha=0.18,lw=0))
    ax.plot([x-0.03,x+0.03],[e,e],color=BLUE,lw=1.4)
TD={'920--921':([1.729,1.745,1.989,2.049,2.064,2.101,2.312,2.339,2.372,2.385],[0.03,0.29,0.12,1.35,0.08,0.08,0.83,0.02,0.23,0.11]),
    '1096--1097':([1.672,1.886,1.972,2.046,2.054,2.292,2.314,2.341,2.349,2.375],[0.09,0.25,0.04,1.95,0.01,0.16,0.38,0.03,0.07,0.02])}
for j,(name,(e,f)) in enumerate(TD.items()):
    x0=0.75+0.42*j
    for ee,ff in zip(e,f):
        ax.plot([x0,x0+0.06+0.18*ff/1.95],[ee,ee],color=RED if ff>1.0 else GREY,lw=1.3 if ff>1.0 else 0.8)
    ax.text(x0+0.08,1.385,name,ha='center',fontsize=5.6)
ax.axhspan(2.04,2.07,color=RED,alpha=0.07,lw=0); 
ax.annotate('',xy=(1.62,1.70),xytext=(1.62,2.05),arrowprops=dict(arrowstyle='<->',lw=0.6,color=DARK))
ax.text(1.65,1.875,r'0.3\,eV',fontsize=6,va='center')
ax.text(0.33,2.52,r'CEPS' '\n' r'whole film',ha='center',fontsize=6,va='top')
ax.text(0.98,2.52,r'TDDFT' '\n' r'film pairs',ha='center',fontsize=6,va='top')
ax.text(1.36,2.085,r'bright, $f>1$',fontsize=5.6,color=RED,ha='left')
ax.text(1.33,1.60,r'dark CT',fontsize=5.6,color=GREY,ha='left')
ax.set_xlim(0,1.85); ax.set_ylim(1.35,2.52); ax.set_yticks([1.4,1.6,1.8,2.0,2.2,2.4]); ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
ax.set_ylabel('excitation energy (eV)')
ax.axvline(0.62,color=LGREY,lw=0.5)
plabel(ax,'a',x=-0.22)
# b: contraction
ax=axs[1]
A=json.load(open('/mnt/project-files/y6-results/ct_rebuild/adaptive.json'))
ny=np.array([x['n_td'] for x in A]); by=np.array([max(x['bound']) for x in A])
P=[json.load(open(f'/mnt/project-files/pentacene-test/run_new_12_{s}.json')) for s in range(5)]
pb=np.median([[max(x[1]) for x in r['cert'][:21]] for r in P],0); pe=np.median([[max(x[0]) for x in r['cert'][:21]] for r in P],0)
Dl=json.load(open('/mnt/project-files/dialect-test/ceps_validation/results.json'))
db=np.array([max(x['bwc']) for x in Dl['cert'][:21]]); de=np.array([max(x['err']) for x in Dl['cert'][:21]])
n=np.arange(21)
ax.plot(n,pb/pb[0],color=GREEN,lw=1.1,label=r'pentacene film, bound (measured)')
ax.plot(n,pe/pb[0],color=GREEN,lw=0.8,ls=(0,(1,1)),label=r'pentacene film, true error')
ax.plot(n,db/db[0],color=PURPLE,lw=1.1,label=r'DIALECT blend, bound (measured)')
ax.plot(n,de/db[0],color=PURPLE,lw=0.8,ls=(0,(1,1)),label=r'DIALECT blend, true error')
ax.plot(ny,by/by[0],color=RED,lw=1.3,ls=(0,(4,1.5)),marker='o',ms=2.6,mfc='white',mew=0.8,label=r'Y6 film, bound (projected)')
ax.set_yscale('log'); ax.set_xlim(0,20); ax.set_ylim(0.01,1.3); ax.set_xticks([0,5,10,15,20])
ax.set_xlabel(r'pairs computed, chosen by the certificate'); ax.set_ylabel('worst-case bound / initial bound')
ax.legend(loc='lower left',fontsize=5.4,handlelength=2.2,borderaxespad=0.2)
ax.text(5.4,by[5]/by[0]*1.25,r'$\pm$%d$\to\pm$%d\,meV'%(round(by[0]),round(by[5])),fontsize=6,color=RED)
plabel(ax,'b',x=-0.25)
save(fig,'fig_y6_certificate')
print(by, pb[:6], db[:6])
