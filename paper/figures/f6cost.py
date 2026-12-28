import sys; sys.path.insert(0,'/home/user/ncs')
from nst import *
import json
T=json.load(open('/mnt/project-files/excitons-rewrite/checks/theory/t1_locality.json'))
Ls=['8','11','14','18','22']
N=[T[l]['N'] for l in Ls]; nb=[T[l]['blocks'] for l in Ls]
m10=[T[l]['m_tau']['eref0.01_tau10'] for l in Ls]; m3=[T[l]['m_tau']['eref0.01_tau3'] for l in Ls]
D=np.load('/mnt/project-files/excitons-rewrite/figures_ncs/code/fig_cost_y6.npz')
fig=plt.figure(figsize=(W2,2.05))
# a
ax=fig.add_axes([0.055,0.17,0.205,0.74])
xx=np.arange(5); wd=0.26
ax.bar(xx-wd,nb,wd,color=LG,lw=0,label='all blocks of the film')
ax.bar(xx,m10,wd,color=SKY,lw=0,label=r'CEPS, bound $b_1$ below 10\,meV')
ax.bar(xx+wd,m3,wd,color=BLUE,lw=0,label=r'CEPS, bound $b_1$ below 3\,meV')
for i in range(5):
    ax.text(xx[i]+wd,m3[i]*1.25,str(m3[i]),ha='center',va='bottom',fontsize=5.2,color=DARK)
ax.set_yscale('log'); ax.set_ylim(1,4e6); ax.set_xticks(xx); ax.set_xticklabels([r'%s'%format(n,',').replace(',',r'\,') for n in N],fontsize=5.6)
ax.set_xlabel('molecules in the film'); ax.set_ylabel('reference calculations')
ax.legend(loc='upper left',fontsize=5.4,handlelength=1.0,handletextpad=0.4,borderaxespad=0.1,labelspacing=0.25)
lab(ax,'a',x=-0.30,y=1.0)
# b
ax=fig.add_axes([0.335,0.17,0.19,0.74])
r=D['r']; wm=D['wm']
k=(r>0)&(wm>1e-16)
ax.scatter(r[k],wm[k],s=1.2,color=GREY,lw=0,alpha=0.55,rasterized=True)
ax.scatter([1.2],[D['wm'][3862]],s=10,color=CRIM,lw=0,zorder=4)
ax.text(6.0,D['wm'][3862],'molecule 3862',fontsize=5.4,va='center',color=CRIM)
ax.set_yscale('log'); ax.set_ylim(1e-16,3); ax.set_xlim(0,120)
ax.set_yticks([1,1e-4,1e-8,1e-12,1e-16])
ax.set_xlabel(r'distance from molecule 3862 (\AA)'); ax.set_ylabel(r'weight of the lowest state')
lab(ax,'b',x=-0.32,y=1.0)
# c
ax=fig.add_axes([0.60,0.17,0.17,0.74])
cs=D['cs']; n=np.arange(1,len(cs)+1)
ax.fill_between(n,0,100*cs,color=SKY,lw=0,alpha=0.45,step='post')
ax.step(n,100*cs,where='post',color=BLUE,lw=0.9)
for i,(q,lb) in enumerate(((0.9,r'90\%'),(0.99,r'99\%'),(0.999,r'99.9\%'))):
    j=int(np.searchsorted(cs,q))+1
    ax.plot([j,j],[0,100*q],color=DARK,lw=0.4,ls=(0,(2,1.5)))
    ax.text(700,58-11*i,r'%s in %d'%(lb,j),fontsize=5.2,color=DARK)
ax.set_xscale('log'); ax.set_xlim(1,3.6e5); ax.set_ylim(0,104)
ax.set_xlabel(r'largest elements of $\varepsilon$, ranked'); ax.set_ylabel(r'share of $b_1$ (\%)')
lab(ax,'c',x=-0.36,y=1.0)
# d
ax=fig.add_axes([0.835,0.17,0.155,0.74])
th=D['theta']; bc=float(D['bc']); bu=float(D['bu'])
E=np.linspace(th+bc+0.01,1560,600)
for frac,col,lb in ((1.0,CRIM,r'mean error $=$ bar'),(0.5,SAFF,r'mean error $=$ bar$/2$')):
    p=np.minimum(1,frac*bu/(E-th-bc)); ax.plot(E/1000,100*p,color=col,lw=1.0,label=lb)
ax.axvline((th+bc+bu)/1000,color=BLUE,lw=0.7)
ax.text((th+bc+bu)/1000+0.0015,62,r'worst case'+'\n'+r'1.512\,eV',fontsize=5.2,color=BLUE,va='top')
ax.set_yscale('log'); ax.set_ylim(0.1,100); ax.set_xlim(1.505,1.56)
ax.set_xticks([1.51,1.53,1.55]); ax.set_yticks([0.1,1,10,100]); ax.set_yticklabels(['0.1','1','10','100'])
ax.set_xlabel(r'energy $E$ (eV)'); ax.set_ylabel(r'bound on Pr$(\lambda_1>E)$ (\%)')
ax.legend(loc='lower left',fontsize=5.2,handlelength=1.0,borderaxespad=0.1,bbox_to_anchor=(0.0,0.0))
lab(ax,'d',x=-0.40,y=1.0)
save(fig,'fig5_cost_error')
