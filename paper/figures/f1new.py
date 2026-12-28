import sys, json; sys.path.insert(0,'/home/user/ncs')
from nst import *
from PIL import Image
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
WMM,HMM=183.0,122.0
fig=plt.figure(figsize=(WMM/25.4,HMM/25.4))
A=fig.add_axes([0,0,1,1]); A.set_xlim(0,WMM); A.set_ylim(0,HMM); A.axis('off')
def ax_mm(x,y,w,h): return fig.add_axes([x/WMM,y/HMM,w/WMM,h/HMM])
def im(f): return np.asarray(Image.open(f).convert('RGB'))
EDGE='#9aa3ad'; FILL='#f6f7f9'
def card(cx,cy,w,h,num,title,sub,col):
    A.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,boxstyle='round,pad=0,rounding_size=2.2',fc='white',ec=EDGE,lw=0.6,zorder=2))
    A.add_patch(FancyBboxPatch((cx-w/2,cy+h/2-6.2),w,6.2,boxstyle='round,pad=0,rounding_size=2.2',fc=col,ec='none',zorder=3,alpha=0.14))
    A.text(cx-w/2+2.2,cy+h/2-3.1,r'\textbf{%s}\;\;%s'%(num,title),fontsize=6.3,va='center',ha='left',zorder=4,color=DARK)
    A.text(cx,cy-h/2+2.0,sub,fontsize=5.5,va='bottom',ha='center',zorder=4,color='#3c434b',linespacing=1.15)
# ---------- ring geometry
C=(96.0,59.0); RX=47.0; RY=36.0
ang=[90,18,-54,-126,162]; cols=[BLUE,TEAL,SAFF,CRIM,PURP]
pos=[(C[0]+RX*np.cos(np.radians(a)),C[1]+RY*np.sin(np.radians(a))) for a in ang]
CW,CH=33.0,30.0
# ring arrows (clockwise)
for i in range(5):
    a0,a1=ang[i],ang[(i+1)%5]
    if a1>a0: a1-=360
    eo=[36,34,24,24,26][i]; so=[22,30,24,24,26][i]
    t=np.linspace(np.radians(a0-so),np.radians(a1+eo),60)
    xs=C[0]+RX*np.cos(t); ys=C[1]+RY*np.sin(t)
    A.plot(xs[:-3],ys[:-3],color='#55606b',lw=0.9,zorder=1,solid_capstyle='round')
    A.add_patch(FancyArrowPatch((xs[-4],ys[-4]),(xs[-1],ys[-1]),arrowstyle='-|>,head_length=2.2,head_width=1.3',color='#55606b',lw=0.9,zorder=1))
# hub
A.add_patch(Circle(C,12.5,fc='#eef1f6',ec='none',zorder=1))
A.text(C[0],C[1]+2.6,r'\textbf{CEPS}',fontsize=11,ha='center',va='center',color=BLUE,zorder=2)
A.text(C[0],C[1]-3.4,'certified exciton\npair selection',fontsize=5.6,ha='center',va='center',color='#3c434b',zorder=2,linespacing=1.1)
titles=[('1','Model every pair block'),('2','Certify the target states'),('3','Rank the pairs that matter'),('4','Compute only those pairs'),('5','Insert and certify again')]
subs=['each element with a worst-case\nerror bar $\\varepsilon_{ij}$',
      'a window for every state,\nproved from the bars',
      'window split into pair\ncontributions $\\eta_P$',
      'TDDFT on the top-ranked\npairs and molecules',
      'reference blocks enter;\nthe windows shrink']
for (x,y),(n,t),s,c in zip(pos,titles,subs,cols): card(x,y,CW,CH,n,t,s,c)
def inset(i,dx=0,dy=0,w=None,h=None):
    x,y=pos[i]; w=w or CW-10; h=h or 10.5
    return ax_mm(x-CW/2+7.5+dx,y-CH/2+11.0+dy,w,h)
# 1: real pair block |H| (LE/CT) of a film pair
MC=json.load(open('/mnt/project-files/y6-results/unity_extract/film_pair_blocks_mc.json'))
F=np.abs(np.array(MC['13126']['full_block'])); lab=MC['13126']['full_labels']
a1=ax_mm(pos[0][0]-CW/2+3.5,pos[0][1]-CH/2+8.2,14,14)
M=np.log10(np.maximum(F,0.3)); np.fill_diagonal(M,np.nan)
from matplotlib.colors import LinearSegmentedColormap as LS
cmb=LS.from_list('b',['#f3f5f9','#9cb6d8','#2c4f8c','#13254a'])
a1.imshow(M,cmap=cmb,vmin=-0.5,vmax=2.3); a1.set_xticks([]); a1.set_yticks([])
for k in range(len(F)): a1.add_patch(Rectangle((k-0.5,k-0.5),1,1,fc=CRIM if lab[k].startswith('CT') else '#59656f',ec='none'))
for s_ in a1.spines.values(): s_.set_linewidth(0.4)
a1t=ax_mm(pos[0][0]+2.5,pos[0][1]-CH/2+8.2,14,14); a1t.axis('off')
from matplotlib.lines import Line2D
hh=[Line2D([],[],marker='s',ls='',ms=3.2,mfc='#59656f',mec='none',label='LE sites'),Line2D([],[],marker='s',ls='',ms=3.2,mfc=CRIM,mec='none',label='CT states'),Line2D([],[],marker='s',ls='',ms=3.2,mfc='#2c4f8c',mec='none',label='couplings')]
a1t.legend(handles=hh,loc='center left',fontsize=5.0,handletextpad=0.2,labelspacing=0.35,borderaxespad=0,frameon=False)
# 2: certified windows of the crystal-trained model (states 1-4)
a2=inset(1)
th=[1.584,1.735,1.775,1.784]; bb=[0.176,0.237,0.760,0.598]
for k,(t_,b_) in enumerate(zip(th,bb)):
    a2.add_patch(Rectangle((k+0.62,t_-b_),0.76,2*b_,fc=TEAL,alpha=0.22,ec='none'))
    a2.plot([k+0.62,k+1.38],[t_,t_],color=TEAL,lw=1.1)
a2.set_xlim(0.4,4.6); a2.set_ylim(0.95,2.6); a2.set_xticks([1,2,3,4]); a2.set_xticklabels([r'$\lambda_1$',r'$\lambda_2$',r'$\lambda_3$',r'$\lambda_4$'],fontsize=5.2)
a2.set_yticks([1.0,1.5,2.0,2.5]); a2.tick_params(labelsize=4.8,length=1.4,pad=1); a2.set_ylabel('eV',fontsize=5,labelpad=1)
# 3: pair contributions (real, one excited state of the film)
d=json.load(open('/mnt/project-files/y6-offline/rank_pairs.json'))['3']['contrib']; v=np.array(sorted(d.values(),reverse=True))[:24]
a3=inset(2)
a3.bar(np.arange(1,len(v)+1),v,width=0.75,color=[SAFF if k<7 else '#c9ced4' for k in range(len(v))],lw=0)
a3.set_xlim(0.2,len(v)+0.8); a3.set_xticks([1,8,16,24]); a3.tick_params(labelsize=4.8,length=1.4,pad=1)
a3.set_ylabel(r'$\eta_P$ (meV)',fontsize=5,labelpad=1); a3.set_xlabel('pair rank of 16\\,455',fontsize=5,labelpad=0.5)
# 4: molecule and its eight computed partners
a4=ax_mm(pos[3][0]-14,pos[3][1]-CH/2+7.4,28,15.6); a4.imshow(im('i_close3862.png'),interpolation='lanczos'); a4.axis('off')
# 5: window shrinking (real, lowest state of the film)
a5=inset(4)
rv=[322.9,143,82,39.6]; a5.bar(range(4),rv,width=0.62,color=PURP,alpha=0.85,lw=0)
a5.set_yscale('log'); a5.set_ylim(20,600); a5.set_yticks([30,100,300]); a5.set_yticklabels(['30','100','300']); a5.minorticks_off(); a5.set_xticks(range(4)); a5.set_xticklabels(['1','2','3','4'],fontsize=4.8)
a5.tick_params(labelsize=4.8,length=1.4,pad=1); a5.set_ylabel(r'$\rho_1$ (meV)',fontsize=5,labelpad=1); a5.set_xlabel('block update',fontsize=5,labelpad=0.5)
for ax in (a2,a3,a5,a1t,a4):
    ax.patch.set_alpha(0)
for ax in (a2,a3,a5):
    for s_ in ('top','right'): ax.spines[s_].set_visible(False)
    for s_ in ('left','bottom'): ax.spines[s_].set_linewidth(0.4)
# ---------- input
A.text(16,112,'Disordered film',fontsize=6.3,ha='center',va='center',color=DARK)
ai=ax_mm(0.5,50,31,58); ai.imshow(im('i_film3862.png'),interpolation='lanczos'); ai.axis('off')
A.text(16,47,'4\\,000 molecules\n16\\,455 contact pairs\nLE/CT Hamiltonian of\n40\\,910 states',fontsize=5.5,ha='center',va='top',color='#3c434b',linespacing=1.15)
A.add_patch(FancyArrowPatch((28,96),(pos[0][0]-CW/2-1,pos[0][1]+4),connectionstyle='arc3,rad=-0.25',arrowstyle='-|>,head_length=2.2,head_width=1.3',color='#55606b',lw=0.9))
# ---------- output
ox=171
A.text(ox,112,'Certified states (eV)',fontsize=6.3,ha='center',va='center',color=DARK)
Y0,Y1,E0,E1=50,104,1.25,2.2
ao=ax_mm(162.5,Y0,15.5,Y1-Y0)
ao.add_patch(Rectangle((0.08,1.584-0.232),0.36,2*0.232,fc='#d5d9de',ec='none'))
ao.plot([0.08,0.44],[1.584,1.584],color='#7d8590',lw=0.9)
ao.add_patch(Rectangle((0.56,1.495-0.040),0.36,0.080,fc=CRIM,ec='none',alpha=0.35))
ao.plot([0.56,0.92],[1.495,1.495],color=CRIM,lw=1.1)
ao.plot([0.04,0.96],[2.05,2.05],color=SAFF,lw=1.4)
ao.set_xlim(0,1); ao.set_ylim(E0,E1); ao.set_xticks([0.26,0.74]); ao.set_xticklabels(['start','end'],fontsize=5.2)
ao.tick_params(labelsize=5,length=1.6,pad=1); ao.patch.set_alpha(0); ao.yaxis.tick_right()
for s_ in ('top','left'): ao.spines[s_].set_visible(False)
for s_ in ('right','bottom'): ao.spines[s_].set_linewidth(0.4); ao.spines[s_].set_visible(True)
def oy(e): return Y0+(Y1-Y0)*(e-E0)/(E1-E0)
A.text(ox-1.5,oy(2.05)+1.0,'bright excitons',fontsize=5.2,va='bottom',ha='center',color='#9a6a1a')
A.text(ox,47,'1.495 eV $\\pm$ 40 meV:\na dark exciton on a\ntwisted molecule,\nevery pair around it\ncomputed',fontsize=5.5,ha='center',va='top',color='#3c434b',linespacing=1.15)
A.add_patch(FancyArrowPatch((pos[1][0]+CW/2+0.5,pos[1][1]),(162.8,pos[1][1]),connectionstyle='arc3,rad=0',arrowstyle='-|>,head_length=2.2,head_width=1.3',color='#55606b',lw=0.9))
save(fig,'fig1_ceps_overview')
