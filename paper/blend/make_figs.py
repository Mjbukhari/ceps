import sys, pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import ListedColormap
sys.path.insert(0,'/home/user/work/code')
OUT='/mnt/project-files/excitons-rewrite/figures/'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':0.6,'axes.spines.top':False,'axes.spines.right':False,
 'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.labelsize':8,'legend.frameon':False})
CERT,COM,ATOM,RAND='#257de0','#f2a600','#ec4647','#9a9a9a'
INK,INK2='#191919','#666666'
PEN,TET,RED='#2c5f8a','#d58a2a','#c0392b'

# ---------- block map of the blend Hamiltonian (structure only, from the sheet geometry)
mols,pairs=pickle.load(open('/home/user/work/code/sheet.pkl','rb'))
import glob
computed=set()
for f in glob.glob('/tmp/zipdata/*/out/pair_*.npz')+glob.glob('/tmp/zipdata/final_all/final all/out*/pair_*.npz'):
    n=f.split('/')[-1]; computed.add((int(n[5:9]),int(n[10:14])))
nLE=200; cti={}
for p in pairs:
    cti[(p['i'],p['j'])]=nLE+len(cti); cti[(p['j'],p['i'])]=nLE+len(cti)
N=nLE+len(cti)
M=np.zeros((N,N),dtype=np.int8)
for m in range(100): M[2*m:2*m+2,2*m:2*m+2]=1     # monomer
for p in pairs:
    i,j=p['i'],p['j']; g=[2*i,2*i+1,2*j,2*j+1,cti[(i,j)],cti[(j,i)]]
    v=3 if (i,j) in computed else 2
    for a in g:
        for b in g:
            if M[a,b]<v: M[a,b]=v
print('N',N,'nonzero frac',(M>0).mean())

def box(ax,x,y,w,h,title,body,fc,ec):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.025',fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h-0.04,title,ha='center',va='top',fontsize=7.6,weight='bold',color=INK,linespacing=1.15)
    ax.text(x+w/2,y+h-0.20,body,ha='center',va='top',fontsize=6.6,color=INK2,linespacing=1.3)
def arrow(ax,x0,y0,x1,y1,color=INK,ls='-',rad=0.0):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=9,lw=1.0,color=color,linestyle=ls,connectionstyle=f'arc3,rad={rad}'))

# ---------- Figure 1: overview (a) workflow, (b) Hamiltonian map
fig=plt.figure(figsize=(7.0,3.0))
ax=fig.add_axes([0.0,0.0,0.62,1.0]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
ax.text(0.01,0.96,'a',fontsize=10,weight='bold',va='top')
W,H=0.21,0.50; y=0.36
box(ax,0.03,y,W,H,'1. Cheap\nHamiltonian','24 TDDFT pairs train\nphysics-based\n$\\Delta$-models; all 341\npair blocks predicted\nin seconds','#f3f6fa','#7d8fa3')
box(ax,0.27,y,W,H,'2. Certificate\n','error bar on each\ntarget state from\n$\\hat H$ and element\nerror bars alone;\nsplit into pairs $\\eta_P$','#fdf1ef','#c0392b')
box(ax,0.51,y,W,H,'3. Recompute\n','only the pairs with\nthe largest $\\eta_P$\nat the reference\nlevel (TDDFT)','#fdf1ef','#c0392b')
box(ax,0.75,y,W,H,'Certified\nspectrum','lowest states\nwith rigorous or\ncalibrated\nerror bars','#eef4fb','#257de0')
for x in (0.24,0.48,0.72): arrow(ax,x+0.006,y+H/2,x+0.028,y+H/2)
arrow(ax,0.615,y-0.02,0.375,y-0.02,color=RED,rad=-0.40)
ax.text(0.495,0.135,'repeat until the error bar is below tolerance\n(geometric contraction, Theorem 5)',ha='center',va='center',fontsize=7,color=RED)
ax2=fig.add_axes([0.665,0.17,0.31,0.73])
cmap=ListedColormap(['#ffffff','#bdbdbd','#b9cde3','#1f4e79'])
Mp=M.reshape(294,3,294,3).max(axis=(1,3))
ax2.imshow(Mp,cmap=cmap,vmin=0,vmax=3,interpolation='nearest',extent=(-0.5,N-0.5,N-0.5,-0.5))
ax2.axhline(nLE-0.5,color=INK,lw=0.6); ax2.axvline(nLE-0.5,color=INK,lw=0.6)
ax2.set_xticks([]); ax2.set_yticks([])
for s in ax2.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
ax2.text(100,140,'LE',ha='center',va='center',fontsize=7.5,weight='bold',bbox=dict(fc='white',ec='none',pad=1.0,alpha=0.9))
ax2.text(nLE+300,140,'$W$  (LE–CT)',ha='center',va='center',fontsize=7.5,weight='bold',bbox=dict(fc='white',ec='none',pad=1.0,alpha=0.9))
ax2.text(nLE+340,nLE+340,'CT',ha='center',va='center',fontsize=7.5,weight='bold',bbox=dict(fc='white',ec='none',pad=1.0,alpha=0.9))
ax2.set_title('b   film Hamiltonian, 882 × 882',fontsize=8,loc='left',x=-0.02)
from matplotlib.patches import Patch
ax2.legend(handles=[Patch(fc='#1f4e79',label='TDDFT pair block (27 of 341)'),Patch(fc='#b9cde3',label='predicted pair block (314)'),Patch(fc='#bdbdbd',label='monomer')],
           loc='upper center',bbox_to_anchor=(0.5,-0.01),fontsize=6.4,handlelength=1.0,ncol=1)
fig.savefig(OUT+'fig_overview.pdf'); fig.savefig(OUT+'fig_overview.png',dpi=300); plt.close(fig)

# ---------- Figure: calculations needed (from Tables 3, 4, 5 of the draft)
fig,axs=plt.subplots(1,2,figsize=(7.0,2.75),gridspec_kw=dict(width_ratios=[1.0,1.55],wspace=0.28))
def bars(ax,labels,series,colors,names,ylim,annot_fmt='{:d}'):
    x=np.arange(len(labels)); k=len(series); wdt=0.8/k
    for s,(vals,c,nm) in enumerate(zip(series,colors,names)):
        xs=x-0.4+wdt*(s+0.5)
        b=ax.bar(xs,vals,wdt*0.86,color=c,label=nm,zorder=2)
        for xx,v in zip(xs,vals):
            if v is None or np.isnan(v): continue
            ax.text(xx,v*1.12,annot_fmt.format(int(v)),ha='center',va='bottom',fontsize=5.6,rotation=90,color=INK)
    ax.set_yscale('log'); ax.set_ylim(*ylim); ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=6.0)
    ax.grid(axis='y',color='#e6e6e6',lw=0.5,zorder=0); ax.tick_params(axis='x',length=0)
lab_a=['P:T\nblend','peryl.\nseed 1','peryl.\nseed 2','peryl.\nseed 3','peryl.\nident.']
bars(axs[0],lab_a,[[53,5,10,10,29],[239,np.nan,np.nan,np.nan,np.nan],[301,328,405,486,542],[np.nan,852,893,840,816]],
     [CERT,COM,ATOM,RAND],['certificate','centre-of-mass distance','nearest-atom distance','random'],(2,3000))
axs[0].set_ylabel('pair calculations for 90%\nof the certified uncertainty')
axs[0].set_title('a   certified uncertainty, three lowest states',fontsize=8,loc='left',x=-0.25)
lab_b=['peryl.\n200','peryl.\n500','peryl.\n1000','peryl.\nident.','anthr.\n200','tetrac.\n200','tetrac.\nHB 100','pentac.\n200']
cert=[100,150,175,225,150,675,315,187]; comd=[200,450,2200,200,900,900,900,600]; atom=[600,2428,4000,750,750,600,900,600]
bars(axs[1],lab_b,[cert,comd,atom],[CERT,COM,ATOM],['certificate','centre-of-mass distance','nearest-atom distance'],(40,20000))
axs[1].set_ylabel('pair calculations to remove\n90% of the true error')
axs[1].set_title('b   known-truth aggregates (exact blocks known)',fontsize=8,loc='left',x=-0.12)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=4,bbox_to_anchor=(0.5,1.02),fontsize=7)
fig.subplots_adjust(top=0.80,bottom=0.17,left=0.09,right=0.99)
fig.savefig(OUT+'fig_cost_summary.pdf'); fig.savefig(OUT+'fig_cost_summary.png',dpi=300); plt.close(fig)

# ---------- TOC graphic (8.25 x 4.45 cm)
fig=plt.figure(figsize=(3.25,1.75)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
from PIL import Image
im=Image.open(OUT+'fig_sheet_3d.png').crop((0,120,1734,1110))
axi=fig.add_axes([0.0,0.08,0.48,0.80]); axi.imshow(im); axi.axis('off')
ax.text(0.24,0.93,'341 pairs, 882 states',ha='center',fontsize=6.5,weight='bold',color=INK)
ax.text(0.24,0.03,'24 TDDFT pairs build the whole film',ha='center',fontsize=5.8,color=INK2)
ax.annotate('',xy=(0.53,0.5),xytext=(0.47,0.5),arrowprops=dict(arrowstyle='-|>',color=RED,lw=1.2))
ax.text(0.785,0.92,'certificate picks the pairs',ha='center',fontsize=6.5,weight='bold',color=INK)
axb=fig.add_axes([0.655,0.22,0.32,0.60])
n=[0,20,40,80]
axb.plot(n,[180,73,34,8],'-o',color=CERT,ms=3.2,lw=1.6,label='certificate')
axb.plot(n,[180,178,164,148],'-o',color=ATOM,ms=3.2,lw=1.6,label='nearest atom')
axb.set_xlabel('recomputed pairs',fontsize=6,labelpad=1); axb.set_ylabel('bound (meV)',fontsize=6,labelpad=1)
axb.tick_params(labelsize=5.5,pad=1); axb.set_xticks(n); axb.set_ylim(0,200)
axb.text(36,52,'certificate',fontsize=5.8,color=CERT,ha='left',va='bottom',weight='bold')
axb.text(80,118,'nearest atom',fontsize=5.8,color=ATOM,ha='right',va='bottom',weight='bold')
fig.savefig(OUT+'toc.pdf'); fig.savefig(OUT+'toc.png',dpi=400); plt.close(fig)
print('ok')
