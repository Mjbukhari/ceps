import sys; sys.path.insert(0,'/home/user/y6fig')
from nstyle import *
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.gridspec import GridSpec
p=np.load('prep.npz');
X0=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0004ps.npz')['X'][0]; dd=np.linalg.norm(X0[:,None]-X0[None],axis=-1); ncount=((dd>0.1)&(dd<1.7)).sum(1)
com=p['com']; core=p['core']; heavy=p['heavy']; bonds=p['bonds']; box=p['box']
X=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0004ps.npz')['X']
PICK=[(920,921),(1923,1934),(3992,3993),(2136,2137),(1096,1097)]   # certificate order 1..5
fig=plt.figure(figsize=(W2,2.2))
gs=GridSpec(1,3,width_ratios=[1.3,1.15,0.55],wspace=0.38,figure=fig)
# a: film
ax=fig.add_subplot(gs[0],projection='3d'); ax.set_proj_type('ortho')
c=com-com.mean(0)
ax.scatter(c[:,0],c[:,1],c[:,2],s=0.35,c=c[:,2],cmap='Greys',vmin=c[:,2].min()-200,vmax=c[:,2].max(),alpha=0.55,lw=0,depthshade=False,rasterized=True)
o=-np.array(com.mean(0)); 
for i0 in (0,1):
  for j0 in (0,1):
    for k0 in (0,1):
      v=o+i0*box[0]+j0*box[1]+k0*box[2]
      for e in range(3):
        if (i0,j0,k0)[e]==0:
          w=v+box[e]; ax.plot([v[0],w[0]],[v[1],w[1]],[v[2],w[2]],color=GREY,lw=0.4)
for n,(a,b) in enumerate(PICK):
    m=0.5*(c[a]+c[b])
    ax.scatter(*m,s=18,color=RED if n in (0,4) else ORANGE,edgecolor='white',lw=0.4,depthshade=False,zorder=10)
    ax.text(m[0]+8,m[1]+8,m[2]+10,str(n+1),fontsize=6,color=DARK,zorder=11)
ax.view_init(elev=18,azim=-58); ax.set_axis_off()
ax.set_box_aspect(np.ptp(c,0))
ax.text2D(0.02,0.98,r'\textbf{a}',transform=ax.transAxes,fontsize=8,va='top')
ax.text2D(0.10,0.98,r'Y6 film, 4\,000 molecules, 748\,000 atoms',transform=ax.transAxes,fontsize=6.5,va='top')
ax.text2D(0.10,0.905,r'16\,455 contact pairs, 300\,K MD',transform=ax.transAxes,fontsize=6.5,va='top',color='#555555')
ax.scatter([],[],s=14,color=RED,label='pair computed by TDDFT'); ax.scatter([],[],s=14,color=ORANGE,label='next pairs chosen by CEPS')
ax.legend(loc='lower left',bbox_to_anchor=(0.0,-0.02),fontsize=5.8,handletextpad=0.2)
# b: tightest pair, side view
ax=fig.add_subplot(gs[1])
a,b=920,921; Y=np.vstack([X[a][heavy],X[b][heavy]]); Yc=Y-Y.mean(0)
U,S,Vt=np.linalg.svd(np.vstack([X[a][core],X[b][core]])-Y.mean(0),full_matrices=False)
ax1,ax2,ax3=Vt
for k,(m,col) in enumerate(((a,BLUE),(b,ORANGE))):
    Z=(X[m]-Y.mean(0)); P=np.c_[Z@ax1,Z@ax2]
    ring=set(i for i in heavy if not (ncount[i]==4))
    for i,j in bonds:
        inr=(i in ring) and (j in ring)
        ax.plot(P[[i,j],0],P[[i,j],1],color=col,lw=1.0 if inr else 0.45,alpha=1.0 if inr else 0.45,solid_capstyle='round',zorder=3-k)
ax.set_aspect('equal'); ax.axis('off')
ax.text(0.0,1.02,r'\textbf{b}',transform=ax.transAxes,fontsize=8,va='bottom')
ax.text(0.10,1.02,r'Closest film contact, 3.21\,\AA',transform=ax.transAxes,fontsize=6.5,va='bottom')
ax.text(0.5,-0.04,r'lowest state: CT, 1.729\,eV (TDDFT)',transform=ax.transAxes,fontsize=6,ha='center',va='top',color='#555555')
# c: cost
ax=fig.add_subplot(gs[2])
val=[16455*3.2, 35.0]
ax.bar([0,1],val,color=[LGREY,RED],width=0.55)
ax.set_yscale('log'); ax.set_ylim(10,6e5); ax.set_xlim(-0.6,1.6)
ax.set_xticks([0,1]); ax.set_xticklabels([r'all pairs',r'CEPS'])
ax.text(0,val[0]*1.25,r'53\,000' '\n' r'{\color[HTML]{666666}16\,455 pairs}',ha='center',va='bottom',fontsize=6,linespacing=1.1)
ax.text(1,val[1]*1.25,r'35' '\n' r'{\color[HTML]{666666}14 runs}',ha='center',va='bottom',fontsize=6,color=RED,linespacing=1.1)
ax.set_ylabel('TDDFT cost (GPU hours)'); ax.tick_params(axis='x',length=0)
ax.text(-0.42,1.02,r'\textbf{c}',transform=ax.transAxes,fontsize=8,va='bottom')
ax.text(-0.22,1.02,r'1\,500$\times$ less TDDFT',transform=ax.transAxes,fontsize=6.5,va='bottom')
save(fig,'fig_y6_overview')
