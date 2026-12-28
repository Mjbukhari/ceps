import sys, json; sys.path.insert(0,'/home/user/y6fig')
from nstyle import *
R=json.load(open('/home/user/y6fig/cheap/coupling_rows.json'))
jq=np.array([r[3] for r in R]); jt=np.array([r[4] for r in R]); dmin=np.array([r[5] for r in R])
fig,axs=plt.subplots(1,3,figsize=(W2,2.15),gridspec_kw=dict(wspace=0.45,width_ratios=[1,1,1.15]))
ax=axs[0]; L=80
ax.plot([-L,L],[-L,L],color=DARK,lw=0.5); ax.fill_between([-L,L],[-L-6.3,L-6.3],[-L+6.3,L+6.3],color=BLUE,alpha=0.12,lw=0)
sc=ax.scatter(jq,jt,s=9,c=dmin,cmap='viridis_r',vmin=3.1,vmax=3.6,edgecolor='white',lw=0.3,zorder=3)
ax.set_xlim(-L,L); ax.set_ylim(-L,L); ax.set_aspect('equal'); ax.set_xticks([-50,0,50]); ax.set_yticks([-50,0,50])
ax.set_xlabel(r'model coupling $J$ (meV)'); ax.set_ylabel(r'TDDFT coupling $J$ (meV)')
rms=np.sqrt(np.mean((jt-jq)**2)); r=np.corrcoef(jq,jt)[0,1]
ax.text(0.04,0.96,r'36 couplings, 10 pairs' '\n' r'rms %.1f\,meV, $r=%.3f$' '\n' r'no fitted parameter'%(rms,r),transform=ax.transAxes,va='top',fontsize=6)
cax=ax.inset_axes([0.56,0.2,0.38,0.04]); cb=fig.colorbar(sc,cax=cax,orientation='horizontal',ticks=[3.1,3.3,3.5]); cb.set_label(r'closest contact (\AA)',fontsize=5.5,labelpad=1); cb.ax.tick_params(labelsize=5.2,length=1.5,pad=1); cb.outline.set_linewidth(0.4)
plabel(ax,'a',x=-0.3)
# b: CT energies, held out
C=[x for x in json.load(open('/mnt/project-files/y6-results/ct_rebuild/ct_rows_all.json')) if x['tddft']==x['tddft']]
m=np.array([x['gap']+x['env']-x['veh'] for x in C]); t=np.array([x['tddft'] for x in C]); d=t-m
pred=np.array([m[i]+np.delete(d,i).mean() for i in range(len(d))])/1000; t=t/1000
ax=axs[1]; lo,hi=1.7,3.0
ax.plot([lo,hi],[lo,hi],color=DARK,lw=0.5)
ax.scatter(pred,t,s=10,color=ORANGE,edgecolor='white',lw=0.3,zorder=3)
ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal')
ax.set_xlabel(r'model CT energy (eV)'); ax.set_ylabel(r'TDDFT CT energy (eV)')
e=(t-pred)*1000
ax.text(0.04,0.96,r'%d CT states, held out' '\n' r'rms %d\,meV, range 1.1\,eV'%(len(t),round(np.sqrt(np.mean(e**2)))),transform=ax.transAxes,va='top',fontsize=6)
plabel(ax,'b',x=-0.3)
# c: unseen film pairs
ax=axs[2]
S=[('920--921','state 1',1.585,0.172,1.729),('920--921','state 2',1.822,0.152,1.745),('1096--1097','state 1',1.738,0.188,1.672),('1096--1097','state 2',1.863,0.169,1.886)]
y=np.arange(len(S))[::-1]
for k,(p,s,mu,b,td) in enumerate(S):
    ax.errorbar(mu,y[k],xerr=b,fmt='o',ms=3,color=BLUE,ecolor=BLUE,elinewidth=2.2,capsize=0,alpha=0.35)
    ax.plot(mu,y[k],'o',ms=3,color=BLUE)
    ax.plot(td,y[k],'D',ms=3.6,color=RED,zorder=4)
ax.set_yticks(y); ax.set_yticklabels([f'{p}\n{s}' for p,s,*_ in S],fontsize=5.8,linespacing=1.0)
ax.set_xlim(1.35,2.1); ax.set_xlabel('excitation energy (eV)'); ax.set_ylim(-0.7,3.7)
ax.plot([],[],'o',color=BLUE,label='CEPS window'); ax.plot([],[],'D',color=RED,label='TDDFT of the film pair')
ax.legend(loc='upper right',fontsize=5.8,handletextpad=0.3,borderaxespad=0.1)
ax.tick_params(axis='y',length=0)
plabel(ax,'c',x=-0.36); ax.text(-0.22,1.02,'Two lowest states of two film pairs',transform=ax.transAxes,fontsize=6.5,va='bottom')
save(fig,'fig_y6_accuracy')
print('rms',rms,r,'ct',np.sqrt(np.mean(e**2)),np.abs(e).max(), t.min(),t.max())
