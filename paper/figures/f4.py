import sys, json; sys.path.insert(0,'/home/user/ncs')
from nst import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
FD=json.load(open('/home/user/y6-ceps-film/results/final/y6_fig_data.json'))
A=json.load(open('/home/user/y6-ceps-film/results/final/adaptive_v8.json'))
ny=np.array([x['n_td'] for x in A]); BB=np.array([x['bound'] for x in A])[:,:2]; E=np.array(A[0]['E'][:2])/1000
B0=BB[0]/1000; B3=BB[ny==3][0]/1000
fig,axs=plt.subplots(1,2,figsize=(W2*0.66,2.35),gridspec_kw=dict(wspace=0.45))
ax=axs[0]
cols=[SKY,BLUE]
for k in range(2):
    ax.step(ny,BB[:,k],where='post',color=cols[k],lw=1.5,label=r'state %d, %.3f\,eV'%(k+1,E[k]))
ax.set_yscale('log'); ax.set_xlim(0,20); ax.set_ylim(15,400); ax.set_xticks([0,5,10,15,20])
import matplotlib.ticker as mt; ax.yaxis.set_minor_formatter(mt.NullFormatter()); ax.set_yticks([20,50,100,200]); ax.set_yticklabels(['20','50','100','200'])
ax.set_xlabel('film pairs computed, ranked by CEPS'); ax.set_ylabel(r'first-order bound (meV)')
ax.legend(loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.4,labelspacing=0.2)
ax=axs[1]
P=[json.load(open(f'/mnt/project-files/pentacene-test/run_new_12_{s}.json')) for s in range(5)]
pb=np.median([[max(x[1]) for x in r['cert'][:21]] for r in P],0)
Dl=json.load(open('/mnt/project-files/dialect-test/ceps_validation/results.json')); db=np.array([max(x['bwc']) for x in Dl['cert'][:21]])
n=np.arange(21); by=BB.max(1)
yi=np.interp(n,ny,by)  # only for plotting steps
ax.step(ny,by/by[0],where='post',color=BLUE,lw=1.5,label=r'Y6 film, 4\,000 molecules (projected)')
ax.step(n,db/db[0],where='post',color=PURP,lw=1.2,label=r'pentacene:tetracene blend (measured)')
ax.step(n,pb/pb[0],where='post',color=TEAL,lw=1.2,label=r'amorphous pentacene (measured)')
ax.set_yscale('log'); ax.set_xlim(0,20); ax.set_ylim(0.08,1.4); ax.set_xticks([0,5,10,15,20]); ax.yaxis.set_minor_formatter(mt.NullFormatter()); ax.set_yticks([0.1,0.2,0.5,1]); ax.set_yticklabels(['0.1','0.2','0.5','1'])
ax.set_xlabel('pairs computed, ranked by CEPS'); ax.set_ylabel('bound relative to start')
ax.legend(loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.4,labelspacing=0.2)
fig.canvas.draw(); Y=max(a.get_position().y1 for a in axs)
for a,l_ in zip(axs,'ab'):
    p=a.get_position(); fig.text(p.x0-0.08,Y+0.2,r'\textbf{%s}'%l_,fontsize=8,va='bottom')
save(fig,'fig4_certificate')
print(B3*1000, by)
