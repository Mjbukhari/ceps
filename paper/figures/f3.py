import sys, json; sys.path.insert(0,'/home/user/ncs')
from nst import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
R=json.load(open('/home/user/y6fig/cheap/coupling_rows.json'))
jq=np.array([r[3] for r in R]); jt=np.array([r[4] for r in R]); dm=np.array([r[5] for r in R])
rms=np.sqrt(np.mean((jt-jq)**2)); rr=np.corrcoef(jq,jt)[0,1]
FD=json.load(open('/home/user/y6-ceps-film/results/final/y6_fig_data.json'))
t=np.array(FD['ct']['film_channel'][0])/1000; pred=np.array(FD['ct']['film_channel'][1])/1000; po=np.array(FD['ct']['own_channel'][1])/1000
rc=np.sqrt(np.mean((t-pred)**2))*1000; ro=np.sqrt(np.mean((t-po)**2))*1000
fig,axs=plt.subplots(1,4,figsize=(W2,2.45),gridspec_kw=dict(wspace=0.55,width_ratios=[1,1,1.05,1.25]))
ax=axs[0]; L=80
ax.fill_between([-L,L],[-L-rms,L-rms],[-L+rms,L+rms],color=SKY,alpha=0.35,lw=0,label=r'$\pm$%.1f\,meV'%rms)
ax.plot([-L,L],[-L,L],color=DARK,lw=0.5)
sc=ax.scatter(jq,jt,s=11,c=dm,cmap='viridis',vmin=3.1,vmax=3.4,edgecolor='white',lw=0.3,zorder=3)
ax.set_xlim(-L,L); ax.set_ylim(-L,L); ax.set_aspect('equal'); ax.set_xticks([-50,0,50]); ax.set_yticks([-50,0,50])
ax.set_xlabel('CEPS coupling (meV)'); ax.set_ylabel('TDDFT coupling (meV)')
ax.scatter([],[],s=11,color=GREY,edgecolor='white',lw=0.3,label=r'36 couplings, $r=%.3f$'%rr)
h,l=ax.get_legend_handles_labels(); ax.legend(h[::-1],l[::-1],loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.3,labelspacing=0.2)
cax=ax.inset_axes([0.56,0.21,0.38,0.045]); cb=fig.colorbar(sc,cax=cax,orientation='horizontal',ticks=[3.1,3.25,3.4]); cb.set_label(r'contact (\AA)',fontsize=5.2,labelpad=0.5); cb.ax.tick_params(labelsize=5,length=1.2,pad=0.8); cb.outline.set_linewidth(0.3)
lab(ax,'a',x=-0.36)
ax=axs[1]; lo,hi=1.7,3.05
ax.fill_between([lo,hi],[lo-rc/1e3,hi-rc/1e3],[lo+rc/1e3,hi+rc/1e3],color=CRIM,alpha=0.12,lw=0,label=r'$\pm$%d\,meV, film route'%round(rc))
ax.plot([lo,hi],[lo,hi],color=DARK,lw=0.5)
ax.scatter(po,t,s=11,color=SAFF,edgecolor='white',lw=0.3,zorder=3,label=r'own orbitals, rms %d\,meV'%round(ro))
ax.scatter(pred,t,s=11,color=CRIM,edgecolor='white',lw=0.3,zorder=4,label=r'film route, rms %d\,meV'%round(rc))
ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal'); ax.set_xticks([1.8,2.2,2.6,3.0]); ax.set_yticks([1.8,2.2,2.6,3.0])
ax.set_xlabel('CEPS CT energy (eV)'); ax.set_ylabel('TDDFT CT energy (eV)')
h,l=ax.get_legend_handles_labels(); ax.legend(h[::-1],l[::-1],loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.3,labelspacing=0.2)
lab(ax,'b',x=-0.36)
ax=axs[2]
S=[]
for key,nm in (('f4268','920--921'),('f5022','1096--1097')):
    q=FD['pairs'][key]
    for k in range(4): S.append((nm,k+1,q['model'][k],q['bound'][k],q['tddft'][k]))
y=np.array([7.6,6.6,5.6,4.6,3.0,2.0,1.0,0.0])
print([(round(mu-b,3)<=td<=round(mu+b,3)) for _,_,mu,b,td in S])
for k,(p,s,mu,b,td) in enumerate(S):
    ax.add_patch(plt.Rectangle((mu-b,y[k]-0.3),2*b,0.6,color=SKY,alpha=0.55,lw=0)); ax.plot([mu,mu],[y[k]-0.3,y[k]+0.3],color=BLUE,lw=1.2)
    ax.plot(td,y[k],'D',ms=3.6,color=CRIM,mec='white',mew=0.3,zorder=4)
ax.set_yticks(y); ax.set_yticklabels([f'state {s}' for p,s,*_ in S],fontsize=5.6); [ax.text(1.40,yy,nm,fontsize=5.6,va='center',color=DARK) for yy,nm in ((7.95,''),)]
for yy,nm in ((8.15,'molecules 920--921'),(3.55,'molecules 1096--1097')): ax.text(1.39,yy,nm,fontsize=5.6,va='center',color=GREY)
ax.set_xlim(1.38,2.38); ax.set_ylim(-0.6,8.4); ax.set_xticks([1.4,1.6,1.8,2.0,2.2]); ax.set_xlabel('excitation energy (eV)'); ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
ax.legend(handles=[Patch(color=SKY,alpha=0.7,lw=0,label='first-order window'),Line2D([],[],color=BLUE,lw=1.2,label='CEPS'),Line2D([],[],marker='D',ls='',ms=3.6,color=CRIM,mec='white',mew=0.3,label='film-pair TDDFT')],loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.3,labelspacing=0.2)
lab(ax,'c',x=-0.42)
ax=axs[3]
TD={'920--921':([1.729,1.745,1.989,2.049,2.064,2.101,2.312,2.339,2.372,2.385],[0.03,0.29,0.12,1.35,0.08,0.08,0.83,0.02,0.23,0.11]),
    '1096--1097':([1.672,1.886,1.972,2.046,2.054,2.292,2.314,2.341,2.349,2.375],[0.09,0.25,0.04,1.95,0.01,0.16,0.38,0.03,0.07,0.02])}
x=np.linspace(1.5,2.5,800); sig=0.04
for (name,(e,f)),col,off in zip(TD.items(),(BLUE,TEAL),(0,0)):
    spec=sum(ff*np.exp(-0.5*((x-ee)/sig)**2) for ee,ff in zip(e,f))
    ax.fill_between(x,0,spec,color=col,alpha=0.22,lw=0); ax.plot(x,spec,color=col,lw=1.0,label='pair '+name)
    ax.vlines(e,0,np.array(f),color=col,lw=0.7)
ax.axvspan(1.66,1.76,color=CRIM,alpha=0.10,lw=0,label='lowest states (CT)')
ax.set_xlim(1.55,2.45); ax.set_ylim(0,2.1); ax.set_xlabel('excitation energy (eV)'); ax.set_ylabel('oscillator strength')
ax.legend(loc='lower left',bbox_to_anchor=(-0.02,1.01),borderaxespad=0,handletextpad=0.4,labelspacing=0.2)
lab(ax,'d',x=-0.26)
fig.canvas.draw()
Y=max(a.get_position().y1 for a in axs)
for a,l_ in zip(axs,'abcd'):
    for t_ in list(a.texts):
        if t_.get_text()==r'\textbf{%s}'%l_: t_.remove()
    p=a.get_position(); fig.text(p.x0-0.045,Y+0.12,r'\textbf{%s}'%l_,fontsize=8,va='bottom')
save(fig,'fig3_accuracy')
