import sys, json; sys.path.insert(0,'/home/user/ncs')
from nst import *
import matplotlib.ticker as mt
Z=np.load('pent_parity.npz'); Jg,Jp=Z['Jg'],Z['Jp']
P=[json.load(open(f'/mnt/project-files/pentacene-test/run_new_12_{s}.json')) for s in range(5)]
Dl=json.load(open('/mnt/project-files/dialect-test/ceps_validation/results.json'))
fig,axs=plt.subplots(1,4,figsize=(W2,2.3),gridspec_kw=dict(wspace=0.5))
ax=axs[0]; L=120
hb=ax.hexbin(Jg,Jp,gridsize=60,extent=(-L,L,-L,L),bins='log',cmap='viridis',mincnt=1,lw=0.05,edgecolors='face')
ax.plot([-L,L],[-L,L],color='#444',lw=0.4)
ax.set_xlim(-L,L); ax.set_ylim(-L,L); ax.set_aspect('equal'); ax.set_xticks([-100,0,100]); ax.set_yticks([-100,0,100])
ax.set_xlabel('TDDFT coupling (meV)'); ax.set_ylabel('CEPS, 12 training pairs (meV)')
cax=ax.inset_axes([0.07,0.86,0.4,0.045]); cb=fig.colorbar(hb,cax=cax,orientation='horizontal'); cb.set_label(r'pairs per bin',fontsize=5.2,labelpad=0.5); cb.ax.tick_params(labelsize=5,length=1.2,pad=0.8); cb.outline.set_linewidth(0.3)
ax.plot([],[],color='#444',lw=0.4,label=r'$y=x$'); ax.scatter([],[],marker='h',s=14,color=plt.cm.viridis(0.6),label=r'4\,927 couplings, $r=0.9992$')
h,l=ax.get_legend_handles_labels(); ax.legend(h[::-1],l[::-1],loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.3,labelspacing=0.2)
ax=axs[1]; n=np.arange(101)
def curves(key): return np.array([[max(x[0]) for x in r[key]] for r in P])
CE=curves('cert'); AE=curves('atom'); OE=curves('com'); RE=np.array([np.mean([[max(x[0]) for x in rr] for rr in r['random']],0) for r in P])
for Y,col,lab_ in ((RE,GREY,'random'),(AE,SAFF,'nearest atom'),(OE,PURP,'centre of mass'),(CE,BLUE,'CEPS certificate')):
    ax.fill_between(n,Y.min(0),Y.max(0),color=col,alpha=0.18,lw=0); ax.plot(n,np.median(Y,0),color=col,lw=1.3 if col==BLUE else 1.0,label=lab_)
ax.set_yscale('log'); ax.set_ylim(0.01,5); ax.set_xlim(0,100); ax.set_xlabel('pairs recomputed'); ax.set_ylabel(r'true error, lowest 3 states (meV)')
ax.yaxis.set_minor_formatter(mt.NullFormatter()); ax.set_yticks([0.01,0.1,1]); ax.set_yticklabels(['0.01','0.1','1'])
h,l=ax.get_legend_handles_labels(); ax.legend(h[::-1],l[::-1],loc='lower left',bbox_to_anchor=(-0.02,1.01),ncol=2,borderaxespad=0,handletextpad=0.3,columnspacing=0.7,labelspacing=0.2)
ax=axs[2]
pe=[];pb=[]
for r in P:
    for Lst in [r['cert'],r['atom'],r['com']]+r['random']:
        for x in Lst: pe+=x[0]; pb+=x[1]
pe,pb=np.array(pe),np.array(pb)
allr=Dl['cert']+Dl['nearest_atom']+[x for rr in Dl['random'] for x in rr]
de=np.array([e for x in allr for e in x['err']]); db=np.array([b for x in allr for b in x['bwc']])
ax.fill_between([1e-3,1e3],[1e-3,1e3],[1e3,1e3],color='#EEF2F7',lw=0,zorder=0)
ax.scatter(np.maximum(pe,1e-3),pb,s=2.5,color=TEAL,alpha=0.35,lw=0,rasterized=True,label=r'amorphous pentacene, %s checks'%f'{len(pe):,}'.replace(',',r'\,'))
ax.scatter(np.maximum(de,1e-3),db,s=2.5,color=PURP,alpha=0.45,lw=0,rasterized=True,label=r'DIALECT blend, %s checks'%f'{len(de):,}'.replace(',',r'\,'))
ax.plot([1e-3,1e3],[1e-3,1e3],color='#444',lw=0.5,label='bound = true error')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-3,300); ax.set_ylim(0.01,300)
ax.set_xlabel('true error (meV)'); ax.set_ylabel('first-order bound (meV)')
ax.xaxis.set_minor_formatter(mt.NullFormatter()); ax.yaxis.set_minor_formatter(mt.NullFormatter())
lg=ax.legend(loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.3,labelspacing=0.2,markerscale=3)
for hnd in lg.legend_handles:
    try: hnd.set_alpha(1)
    except Exception: pass
ax=axs[3]; nn=np.arange(len(Dl['cert']))
E=np.array([max(x['err']) for x in Dl['cert']]); EN=np.array([max(x['err']) for x in Dl['nearest_atom']]); ER=np.array([[max(x['err']) for x in rr] for rr in Dl['random']])
B=np.array([max(x['bwc']) for x in Dl['cert']])
ax.fill_between(nn,E,B,color=SKY,alpha=0.35,lw=0,label='first-order margin')
ax.fill_between(nn,ER.min(0),ER.max(0),color=GREY,alpha=0.18,lw=0)
ax.plot(nn,ER.mean(0),color=GREY,lw=1.0,label='random'); ax.plot(nn,EN,color=SAFF,lw=1.0,label='nearest atom'); ax.plot(nn,E,color=BLUE,lw=1.3,label='CEPS certificate')
ax.set_yscale('log'); ax.set_xlim(0,80); ax.set_ylim(0.03,150); ax.set_xticks([0,20,40,60,80]); ax.set_xlabel('pairs recomputed'); ax.set_ylabel('true error, lowest 3 states (meV)')
ax.yaxis.set_minor_formatter(mt.NullFormatter()); ax.set_yticks([0.1,1,10,100]); ax.set_yticklabels(['0.1','1','10','100'])
h,l=ax.get_legend_handles_labels(); ax.legend(h[::-1],l[::-1],loc='lower left',bbox_to_anchor=(-0.02,1.01),ncol=2,borderaxespad=0,handletextpad=0.3,columnspacing=0.7,labelspacing=0.2)
fig.canvas.draw(); Y=max(a.get_position().y1 for a in axs)
for a,l_ in zip(axs,'abcd'):
    p=a.get_position(); fig.text(p.x0-0.05,Y+0.17,r'\textbf{%s}'%l_,fontsize=8,va='bottom')
save(fig,'fig5_verification')
print('pent viol',(pb<pe).sum(),'dial viol',(db<de).sum())
