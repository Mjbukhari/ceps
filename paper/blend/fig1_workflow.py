import sys; sys.path.insert(0,'/home/user/work/code')
from style import *; from render import *
from load import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
INK='#222'; BLUE='#2F5DA8'
fig=plt.figure(figsize=(SC1,3.3))
A=fig.add_axes([0,0,1,1]); A.set_xlim(0,100); A.set_ylim(0,48); A.axis('off')
A.add_patch(FancyBboxPatch((0.6,0.6),37.4,46.8,boxstyle='round,pad=0,rounding_size=1.2',fc='#E3EAF5',ec='none'))
A.add_patch(FancyBboxPatch((39.0,0.6),60.4,46.8,boxstyle='round,pad=0,rounding_size=1.2',fc='#EEF0F3',ec='none'))
A.text(19.3,46.2,r'\textbf{Training}',ha='center',va='top',fontsize=10)
A.text(69.2,46.2,r'\textbf{Certified prediction with CEPS}',ha='center',va='top',fontsize=10)
def box(x,y,w,h,t,fs=6.6,fc='white',ec='#555',tc=INK,lw=0.7):
    A.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.6',fc=fc,ec=ec,lw=lw))
    A.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=tc,linespacing=1.3)
def barrow(p,q,w=2.3):
    A.add_patch(FancyArrowPatch(p,q,arrowstyle=f'simple,head_length={w*1.9},head_width={w*2.2},tail_width={w}',fc='white',ec='#333',lw=0.6,mutation_scale=1,shrinkA=0,shrinkB=0))
def line_arrow(p,q,c='#333',rad=0.0):
    A.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>,head_length=3,head_width=1.8',color=c,lw=0.9,connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0))
def model(x,y,w=7.5,h=5.5,t=r'$\Delta$-model'):
    A.add_patch(Polygon([[x,y+h],[x+w,y+h],[x+w*0.8,y],[x+w*0.2,y]],closed=True,fc=BLUE,ec='none'))
    A.text(x+w/2,y+h*0.55,t,ha='center',va='center',fontsize=6.8,color='white')
# ---- training panel
ax=fig.add_axes([0.02,0.62,0.13,0.2]); i,j=97,98; mi,mj=mols[i],mols[j]; c0=(mi['C'].mean(0)+mj['C'].mean(0))/2
draw(ax,[dict(C=mi['C']-c0,H=mi['H']-c0,color=PEN),dict(C=mj['C']-c0,H=mj['H']-c0,color=PEN)],rot(-15,-40)@np.array([[0,0,1],[0,1,0],[-1,0,0]]),rC=0.5,rH=0.28,lw=0.7)
A.text(8.5,27.0,'24 pair structures',ha='center',fontsize=6.3)
barrow((16.2,35),(21.0,35)); A.text(18.6,37.3,'TDDFT',ha='center',fontsize=6.2)
# heatmap of the real TDDFT block
axh=fig.add_axes([0.225,0.62,0.085,0.19]); Hm=blocks[(97,98)]['H']*HA*1000; off=Hm-np.diag(np.diag(Hm)); v=np.abs(off).max()
axh.imshow(off,cmap='RdBu_r',vmin=-v,vmax=v); axh.set_xticks([]); axh.set_yticks([])
for s_ in axh.spines.values(): s_.set_linewidth(0.5)
A.text(26.7,27.0,r'reference pair block'+'\n'+r'$6\times 6$, $\omega$B97X/6-31G',ha='center',fontsize=6.1,va='top')
box(2.5,12.5,13,7.2,r'descriptors'+'\n'+r'$J^{c}$, $S_{ll}$, $S_{hh}$, $V_q$')
barrow((15.8,16.1),(19.2,16.1))
model(19.6,13.4)
line_arrow((26.7,23.4),(25.0,19.2))
A.text(27.6,21.2,'fit',fontsize=6.2,ha='left')
barrow((23.35,13.1),(23.35,9.6))
box(16.5,2.4,13.7,6.8,r'element error bars'+'\n'+r'$\varepsilon_{ij}$ (leave one out)')
# ---- certified prediction panel
ax2=fig.add_axes([0.40,0.60,0.12,0.22])
sub=[m for m in mols if m['center'][0]<26 and m['center'][1]<20]
draw(ax2,[dict(C=m['C'],H=None,color=PEN if m['n_rings']==5 else TET) for m in sub],rot(-15,-14),rC=0.55,lw=0.4,hyd=False)
A.text(46.0,27.0,'film structure',ha='center',fontsize=6.3)
barrow((52.7,35),(56.6,35)); A.text(54.7,37.3,'split',ha='center',fontsize=6.2)
box(57.0,31.0,10.0,8.0,r'341 pairs'+'\n'+r'descriptors'+'\n'+r'in seconds')
barrow((67.3,35),(70.5,35))
model(70.8,32.2)
barrow((78.6,35),(81.8,35))
ax3=fig.add_axes([0.825,0.63,0.11,0.2])
nLE=200; N=882
for k,p in enumerate(pairs):
    a,b=p['i'],p['j']; c=TDDFT if (a,b) in blocks else '#AEB9C4'; s=2.0 if (a,b) in blocks else 0.25
    for (r,cc) in [(2*a,2*b),(2*b,2*a),(2*a,nLE+2*k),(nLE+2*k,2*a),(nLE+2*k,nLE+2*k)]: ax3.scatter(cc,r,s=s,c=c,marker='s',lw=0)
ax3.plot(range(0,200,2),range(0,200,2),'s',ms=0.6,color='#E0A800')
ax3.set_xlim(0,N); ax3.set_ylim(N,0); ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_aspect('equal')
for s_ in ax3.spines.values(): s_.set_linewidth(0.5)
A.text(88.0,27.0,r'film Hamiltonian $\hat H$ ($882\times 882$)',ha='center',fontsize=6.3)
barrow((88.0,25.2),(88.0,21.6))
box(77.3,13.0,21.4,8.2,r'certificate'+'\n'+r'$|\lambda_k(\hat H)-\lambda_k(H)| \le b_k$'+'\n'+r'$b_k$ split into pair shares $\eta_P$',fs=6.0,ec=BLUE,lw=0.9)
barrow((77.0,17.1),(73.4,17.1))
box(52.8,13.0,20.3,8.2,r'recompute by TDDFT'+'\n'+r'the pairs with largest $\eta_P$'+'\n'+r'their $\varepsilon_{ij}\to 0$',fs=6.2,ec=CERT,tc=CERT,lw=0.9)
line_arrow((62.0,21.4),(62.0,30.6),c=CERT); A.text(62.7,25.6,r'update $\hat H$',fontsize=6.0,color=CERT,va='center')
barrow((88.0,12.7),(88.0,9.6))
box(78.0,2.4,20.0,6.8,r'certified energies $\lambda_k(\hat H)\pm b_k$'+'\n'+r'when $b_k$ is below tolerance',fs=6.2,ec=BLUE,tc=BLUE,lw=0.9)
box(41.0,2.4,35.0,6.8,r'\textit{never used:} the film reference $H$, a supersystem'+'\n'+r'calculation, or a guess of where the excitons live',fs=5.9,fc='#F7F7F7',ec='#999')
save(fig,'fig1_workflow')
