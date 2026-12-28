import sys, json; sys.path.insert(0,'/home/user/ncs')
from nst import *
from PIL import Image
from matplotlib.lines import Line2D
D=np.load('/mnt/project-files/y6-results/certificate/film4_feats.npz'); F=D['F']; P=D['pairs']
J=np.abs(F[:,0]); dmin=P[:,3]; dcom=P[:,4]
PICK=[6683,5022,4268,4618,3404]; COMP=[False,True,True,False,False]
Pj=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
R=json.load(open('/home/user/y6fig/cheap/coupling_rows.json'))
cr={}
for r in R:
    if r[1]==0 and r[2]==0: cr[r[0]]=abs(r[4])
cx=[Pj['pairs'][c]['min_heavy_dist'] for c in sorted(cr)]; cy=[cr[c] for c in sorted(cr)]
def im(f): return np.asarray(Image.open(f).convert('RGB'))
fig=plt.figure(figsize=(W2,5.0))
axa=fig.add_axes([0.0,0.40,0.40,0.60]); axa.imshow(im('i_film.png'),interpolation='lanczos'); axa.axis('off'); lab(axa,'a',x=0.0,y=0.95)
h=[Line2D([],[],marker='s',ls='',ms=4.5,mfc='#59656f',mec='none',label=r'4\,000 Y6 molecules, 748\,000 atoms'),
   Line2D([],[],marker='s',ls='',ms=4.5,mfc=CRIM,mec='none',label=r'TDDFT film pairs, molecule A'),
   Line2D([],[],marker='s',ls='',ms=4.5,mfc=TEAL,mec='none',label=r'TDDFT film pairs, molecule B')]
fig.legend(handles=h,loc='upper left',bbox_to_anchor=(0.02,0.425),fontsize=5.8,handletextpad=0.3,labelspacing=0.3,borderaxespad=0)
W=0.19; X0=0.42; rows=[0.735,0.43]
slots=[(X0,rows[0]),(X0+W,rows[0]),(X0+2*W,rows[0]),(X0,rows[1]),(X0+W,rows[1])]
DM=[P[s,3] for s in PICK]
for k,(px,py) in enumerate(slots):
    ax=fig.add_axes([px,py+0.04,W-0.01,0.22]); ax.imshow(im(f'i_pair{k+1}.png'),interpolation='lanczos'); ax.axis('off'); ax.set_anchor('S')
    t=fig.add_axes([px,py,W-0.01,0.035]); t.axis('off'); t.set_xlim(0,1); t.set_ylim(0,1)
    t.plot(0.30,0.5,'o',ms=4,color=CRIM if COMP[k] else SAFF,mec='none'); t.text(0.36,0.5,r'rank %d \quad %.2f\,\AA'%(k+1,DM[k]),va='center',fontsize=6)
    if k==0: lab(ax,'b',x=-0.02,y=1.0)
axl=fig.add_axes([X0+2*W+0.01,rows[1],W-0.01,0.27]); axl.axis('off')
h2=[Line2D([],[],marker='o',ls='',ms=4,mfc=CRIM,mec='none',label='computed by TDDFT'),Line2D([],[],marker='o',ls='',ms=4,mfc=SAFF,mec='none',label='next to compute')]
l1=axl.legend(handles=h2,loc='upper left',fontsize=5.8,handletextpad=0.3,title='certificate rank, closest contact',title_fontsize=5.8,alignment='left',borderaxespad=0); axl.add_artist(l1)
CPK={'N':'#3050F8','O':'#E8202A','S':'#E8C21F','F':'#3FBF4A'}
h3=[Line2D([],[],marker='o',ls='',ms=4,mfc=c,mec='none',label=e) for e,c in CPK.items()]+[Line2D([],[],color='#b9bfc5',lw=1.4,label='alkyl chain')]
axl.legend(handles=h3,loc='upper left',bbox_to_anchor=(0,0.55),fontsize=5.8,handletextpad=0.3,labelspacing=0.25,ncol=2,columnspacing=0.8,borderaxespad=0)
# c: ranks
axc=fig.add_axes([0.07,0.06,0.36,0.27])
def rank(v,desc):
    o=np.argsort(-v if desc else v); r=np.empty(len(v),int); r[o]=np.arange(1,len(v)+1); return r
rules=[('closest contact',rank(dmin,False)),('centre-of-mass distance',rank(dcom,False)),(r'excitonic coupling $|J|$',rank(J,True))]
for y,(name,r) in enumerate(rules[::-1]):
    axc.add_patch(plt.Rectangle((1,y-0.16),16455,0.32,color=LG,lw=0))
    axc.add_patch(plt.Rectangle((1,y-0.16),164,0.32,color=GREY,lw=0))
    for k,s in enumerate(PICK):
        axc.plot(r[s],y,'o',ms=4.2,color=CRIM if COMP[k] else SAFF,mec='white',mew=0.4,zorder=3)
axc.set_yticks(range(3)); axc.set_yticklabels([n for n,_ in rules[::-1]]); axc.set_xlim(0,16455); axc.set_xticks([0,4000,8000,12000,16000]); axc.set_xticklabels([r'1',r'4\,000',r'8\,000',r'12\,000',r'16\,000']); axc.set_ylim(-0.6,3.2)
axc.set_xlabel(r'rank among 16\,455 film pairs'); axc.tick_params(axis='y',length=0); axc.spines['left'].set_visible(False)
hc=[plt.Rectangle((0,0),1,1,color=GREY,lw=0,label=r'top 1\% under the rule'),Line2D([],[],marker='o',ls='',ms=4,mfc=CRIM,mec='white',label='computed pairs'),Line2D([],[],marker='o',ls='',ms=4,mfc=SAFF,mec='white',label='next pairs')]
axc.legend(handles=hc,loc='upper left',ncol=3,fontsize=5.6,handletextpad=0.3,columnspacing=0.8,borderaxespad=0)
lab(axc,'c',x=-0.42,y=1.0)
# d: landscape
axd=fig.add_axes([0.58,0.06,0.33,0.27])
hb=axd.hexbin(dmin,J,gridsize=(46,28),extent=(2.55,5.0,0,70),bins='log',cmap='Greys',mincnt=1,lw=0.1,edgecolors='face')
axd.scatter(cx,cy,s=16,color=BLUE,edgecolor='white',lw=0.5,zorder=3,label='crystal training pairs')
for k,s in enumerate(PICK): axd.scatter(dmin[s],J[s],s=16,color=CRIM if COMP[k] else SAFF,edgecolor='white',lw=0.5,zorder=4)
axd.scatter([],[],s=16,color=CRIM,edgecolor='white',lw=0.5,label='computed film pairs'); axd.scatter([],[],s=16,color=SAFF,edgecolor='white',lw=0.5,label='next film pairs')
axd.set_xlim(2.55,5.0); axd.set_ylim(0,75); axd.set_xlabel(r'closest heavy-atom contact (\AA)'); axd.set_ylabel(r'$|J|$ of the lowest LE pair (meV)')
axd.legend(loc='upper right',fontsize=5.6,handletextpad=0.2,borderaxespad=0.1)
cb=fig.colorbar(hb,ax=axd,fraction=0.05,pad=0.02); cb.set_label('film pairs per bin',fontsize=5.8); cb.ax.tick_params(labelsize=5.4,length=1.5); cb.outline.set_linewidth(0.4)
lab(axd,'d',x=-0.2,y=1.0)
save(fig,'fig2_y6_film')
