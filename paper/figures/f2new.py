import sys; sys.path.insert(0,'/home/user/ncs')
from nst import *
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap as LS
def im(f): return np.asarray(Image.open(f).convert('RGB'))
d=np.load('twist_mono.npz'); ids=d['ids']; E=d['E']/1000; f=d['f']; tt=d['tt']; tall=d['tall']
fig=plt.figure(figsize=(W2,4.25))
# a: film + close-up
axa=fig.add_axes([0.0,0.46,0.25,0.54]); axa.imshow(im('i_film3862.png'),interpolation='lanczos'); axa.axis('off')
fig.text(0.005,0.975,r'\textbf{a}',fontsize=8,va='top')
axz=fig.add_axes([0.235,0.56,0.36,0.42]); axz.imshow(im('i_close3862.png'),interpolation='lanczos'); axz.axis('off')
h=[Line2D([],[],marker='s',ls='',ms=4.5,mfc=CRIM,mec='none',label=r'molecule 3862 (end group twisted $82^\circ$)'),
   Line2D([],[],marker='s',ls='',ms=4.5,mfc=TEAL,mec='none',label=r'its eight contact partners, all computed by TDDFT'),
   Line2D([],[],marker='s',ls='',ms=4.5,mfc='#8794a2',mec='none',label=r'4\,000 Y6 molecules, 748\,000 atoms')]
fig.legend(handles=h,loc='upper left',bbox_to_anchor=(0.30,0.575),fontsize=5.8,handletextpad=0.3,labelspacing=0.3,borderaxespad=0)
# b: S1 vs twist
axb=fig.add_axes([0.665,0.58,0.25,0.38])
cm=LS.from_list('f',['#f2d9a6','#e3a33b','#a4243b','#4a1530'])
o=np.argsort(f)
sc=axb.scatter(tt[o],E[o],c=f[o],cmap=cm,vmin=0,vmax=2.0,s=9,edgecolor='white',lw=0.35,zorder=3)
k=list(ids).index(3862)
axb.annotate(r'3862',xy=(tt[k],E[k]),xytext=(tt[k]-26,E[k]-0.02),fontsize=5.8,va='center',arrowprops=dict(arrowstyle='-',lw=0.4,color=DARK,shrinkA=0,shrinkB=2.5))
axb.set_xlim(0,90); axb.set_xticks([0,30,60,90]); axb.set_ylim(1.30,2.35)
axb.set_xlabel(r'largest end-group twist (deg)'); axb.set_ylabel(r'S$_1$ of the film molecule (eV)')
cb=fig.colorbar(sc,ax=axb,fraction=0.06,pad=0.03); cb.set_label(r'oscillator strength $f$',fontsize=5.8); cb.ax.tick_params(labelsize=5.4,length=1.5); cb.outline.set_linewidth(0.4)
lab(axb,'b',x=-0.30,y=1.0)
# c: twist distribution
axc=fig.add_axes([0.07,0.08,0.38,0.33])
bins=np.arange(0,95,5); hcnt,_=np.histogram(tall,bins)
for i in range(len(hcnt)):
    if hcnt[i]==0: continue
    axc.bar(bins[i]+2.5,hcnt[i],width=4.4,color=CRIM if bins[i]>=60 else '#9aa5b1',lw=0)
axc.set_yscale('log'); axc.set_ylim(0.7,3000); axc.set_xlim(0,90); axc.set_xticks([0,15,30,45,60,75,90])
axc.set_xlabel(r'largest end-group twist (deg)'); axc.set_ylabel('molecules in the film')
hc=[plt.Rectangle((0,0),1,1,color='#9aa5b1',lw=0,label=r'3\,983 molecules'),plt.Rectangle((0,0),1,1,color=CRIM,lw=0,label=r'17 molecules beyond $60^\circ$ (0.43\%)')]
axc.legend(handles=hc,loc='upper right',fontsize=5.8,handletextpad=0.4,borderaxespad=0.2)
lab(axc,'c',x=-0.17,y=1.0)
# d: state-1 window through the run
axd=fig.add_axes([0.66,0.08,0.27,0.33])
st=[('crystal pairs only',232.2,176.4,1.584),
    (r'round 1: 16 pairs, 63 molecules',1761,1479.5,1.580),
    (r'round 2: 32 pairs, 108 molecules',1700,1403.4,1.331),
    (r'round 3: 48 pairs, 152 molecules',322.9,108.2,1.504),
    (r'multi-channel CT blocks',143,84,1.494),
    (r'self-consistent folding',82,50,1.495),
    (r'1 meV numerical bars',39.6,17.4,1.495)]
n=len(st)
for i,(nm,rho,b1,e) in enumerate(st):
    y=n-1-i
    axd.barh(y,rho,height=0.62,color=SKY,lw=0,left=1)
    axd.barh(y,b1,height=0.62,color=BLUE,lw=0,left=1)
    axd.text(rho*1.12,y,r'%.3f\,eV'%e,va='center',fontsize=5.4,color=DARK)
axd.set_xscale('log'); axd.set_xlim(10,9000); axd.set_ylim(-0.6,n-0.4)
axd.set_yticks(range(n)); axd.set_yticklabels([s[0] for s in st][::-1],fontsize=5.6); axd.tick_params(axis='y',length=0); axd.spines['left'].set_visible(False)
axd.set_xlabel(r'half-width of the lowest state (meV)')
hd=[plt.Rectangle((0,0),1,1,color=SKY,lw=0,label=r'certified radius $\rho_1$'),plt.Rectangle((0,0),1,1,color=BLUE,lw=0,label=r'first-order bound $b_1$')]
axd.legend(handles=hd,loc='lower right',fontsize=5.6,handletextpad=0.4,borderaxespad=0.2)
lab(axd,'d',x=-0.92,y=1.0)
save(fig,'fig2_y6_twist')
