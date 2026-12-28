import sys; sys.path.insert(0,'/home/user/work/code')
from style import *; from render import *
from load import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
INK='#333333'; RULE='#7F8C99'; ACC='#1F4E79'; HOT=CERT
fig=plt.figure(figsize=(SC1,3.35))
A=fig.add_axes([0,0,1,1]); A.set_xlim(0,100); A.set_ylim(0,48.5); A.axis('off')
def box(x,y,w,h,title,lines,ec=RULE,tc=ACC,top=None):
    A.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.8',fc='white',ec=ec,lw=0.8))
    A.text(x+w/2,y+h-1.3,r'\textbf{'+title+'}',ha='center',va='top',fontsize=7.6,color=tc)
    A.plot([x+1.2,x+w-1.2],[y+h-4.0,y+h-4.0],color=ec,lw=0.4)
    L=lines.split('\n'); step=2.5
    y0=(y+1.3+step*(len(L)-1)) if top is None else (y+(h-4.0)/2+step*(len(L)-1)/2)
    for n,l in enumerate(L):
        A.text(x+w/2,y0-n*step,l,ha='center',va='center',fontsize=6.6,color=INK)
def arrow(p,q,c=INK,rad=0.0,lw=0.9):
    A.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>,head_length=3.2,head_width=1.8',color=c,lw=lw,connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0))
yT=28.5; hT=19; w=22.2
xs=[1,26.25,51.5,76.75]
box(xs[0],yT,w,hT,'1. Reference pairs',r'24 TDDFT pair blocks'+'\n'+r'($\omega$B97X/6-31G)')
box(xs[1],yT,w,hT,'2. Cheap model',r'$\Delta$-models on descriptors'+'\n'+r'$J^{c}$, $S_{ll}$, $S_{hh}$, $V_q$'+'\n'+r'element error bars $\varepsilon_{ij}$')
box(xs[2],yT,w,hT,r'3. Film Hamiltonian $\hat H$',r'all 341 pair blocks'+'\n'+r'882 LE and CT states')
box(xs[3],yT,w,hT,'4. Certificate',r'error bar $b_k$ on each state'+'\n'+r'and the share $\eta_{P,k}$ of every pair')
for k in range(3): arrow((xs[k]+w+0.2,yT+hT/2),(xs[k+1]-0.2,yT+hT/2))
cx=xs[3]+w/2; cy=19.3; dx,dy=7.5,5.2
A.add_patch(Polygon([[cx-dx,cy],[cx,cy+dy],[cx+dx,cy],[cx,cy-dy]],closed=True,fc='white',ec=RULE,lw=0.8))
A.text(cx,cy,r'$b_k \le \tau$\,?',ha='center',va='center',fontsize=7.4,color=INK)
arrow((cx,yT-0.2),(cx,cy+dy+0.2))
bxR=xs[2]; bwR=w
box(bxR,13.8,bwR,11,'5. Refine',r'recompute by TDDFT the pairs'+'\n'+r'with the largest $\eta_P$; $\varepsilon_{ij} \to 0$',ec=HOT,tc=HOT,top=1)
arrow((cx-dx-0.2,cy),(bxR+bwR+0.2,cy),c=HOT); A.text((cx-dx+bxR+bwR)/2,cy+1.4,'no',ha='center',fontsize=6.5,color=HOT)
box(xs[3],1,w,9.3,'Certified energies',r'$\lambda_k(\hat H)\pm b_k$, with $b_k\le\tau$',ec=ACC,top=1)
arrow((cx,cy-dy-0.2),(cx,10.5),c=ACC); A.text(cx+1.0,12.6,'yes',fontsize=6.5,color=ACC,va='center')
arrow((bxR+bwR/2,25.0),(bxR+bwR/2,yT-0.2),c=HOT)
A.text(bxR+bwR/2+1.0,26.7,r'updated $\hat H$',fontsize=6.3,color=HOT,va='center')
box(1,13.8,47.45,11,'What the loop never needs',r'the reference Hamiltonian $H$ of the film, a supersystem calculation,'+'\n'+r'or a guess of where the excitons live',top=1,tc=INK)
# icons
ax1=fig.add_axes([0.035,0.675,0.19,0.2])
i,j=97,98; mi,mj=mols[i],mols[j]; c0=(mi['C'].mean(0)+mj['C'].mean(0))/2
draw(ax1,[dict(C=mi['C']-c0,H=mi['H']-c0,color=PEN),dict(C=mj['C']-c0,H=mj['H']-c0,color=PEN)],rot(-15,-40)@np.array([[0,0,1],[0,1,0],[-1,0,0]]),rC=0.45,rH=0.25,lw=0.8)
ax3=fig.add_axes([0.588,0.705,0.08,0.165])
nLE=200; N=882
for k,p in enumerate(pairs):
    a,b=p['i'],p['j']; c=TDDFT if (a,b) in blocks else '#B8C2CC'; s=2.2 if (a,b) in blocks else 0.25
    for (r,cc) in [(2*a,2*b),(2*b,2*a),(2*a,nLE+2*k),(nLE+2*k,2*a),(nLE+2*k,nLE+2*k)]:
        ax3.scatter(cc,r,s=s,c=c,marker='s',lw=0)
ax3.set_xlim(0,N); ax3.set_ylim(N,0); ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_aspect('equal')
for s_ in ax3.spines.values(): s_.set_linewidth(0.4); s_.set_color(RULE)
ax3.tick_params(top=False,right=False)
# eq icon for model and certificate
A.text(xs[1]+w/2,yT+hT-7.2,r'$\hat H_P = f_\theta(\mathbf{d}_P)$',ha='center',va='center',fontsize=8.5,color=ACC)
A.text(xs[3]+w/2,yT+hT-7.4,r'$|\lambda_k(\hat H)-\lambda_k(H)|$'+'\n'+r'$\le \textstyle\sum_P \eta_{P,k}$',ha='center',va='center',fontsize=7.2,color=ACC,linespacing=1.6)
save(fig,'fig_workflow')
