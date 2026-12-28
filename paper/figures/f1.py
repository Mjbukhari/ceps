import sys; sys.path.insert(0,'/home/user/ncs')
from nst import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import ListedColormap
from PIL import Image
D=np.load('/mnt/project-files/y6-results/certificate/film4_feats.npz'); P=D['pairs'].astype(float)
# real block structure of a 12-molecule cluster of the film
import collections
nb=collections.defaultdict(set)
for i,j,*_ in P: nb[int(i)].add(int(j)); nb[int(j)].add(int(i))
mols=[920]; 
while len(mols)<9:
    for m in list(mols):
        for q in sorted(nb[m]):
            if q not in mols and len(mols)<9: mols.append(q)
ix={m:k for k,m in enumerate(mols)}
pp=[(int(i),int(j)) for i,j,*_ in P if int(i) in ix and int(j) in ix]
nle=2*len(mols); dim=nle+2*len(pp); M=np.zeros((dim,dim))
for k in range(len(mols)):
    for a in (0,1):
        M[2*k+a,2*k+a]=1
    M[2*k,2*k+1]=M[2*k+1,2*k]=1
for q,(i,j) in enumerate(pp):
    a,b=ix[i],ix[j]; c=nle+2*q
    for s in (0,1):
        for t in (0,1): M[2*a+s,2*b+t]=M[2*b+t,2*a+s]=2
    for s in (0,1):
        for cc in (c,c+1):
            for m_ in (a,b): M[2*m_+s,cc]=M[cc,2*m_+s]=3
    M[c,c]=M[c+1,c+1]=4; M[c,c+1]=M[c+1,c]=4
cm=ListedColormap(['white',BLUE,SKY,SAFF,CRIM])
fig=plt.figure(figsize=(W2,2.6)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,183); ax.set_ylim(-2,64); ax.axis('off')
def box(x,y,w,h,t):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=2',fc='white',ec='#AEB7C2',lw=0.6,zorder=1))
    ax.add_patch(FancyBboxPatch((x,y+h-6.2),w,6.2,boxstyle='round,pad=0.3,rounding_size=2',fc='#E6ECF4',ec='none',zorder=1.5))
    ax.text(x+2,y+h-3.1,t,fontsize=6.8,va='center',ha='left',zorder=2)
def img(f,x,y,w):
    im=np.asarray(Image.open(f).convert('RGB')); a=im.shape[0]/im.shape[1]; ax.imshow(im,extent=(x,x+w,y,y+w*a),zorder=3,interpolation='lanczos'); return w*a
def lines(x,y,L,dy=3.1,**k):
    for i,s in enumerate(L): ax.text(x,y-i*dy,s,fontsize=6,ha='left',va='top',zorder=3,**k)
def arrow(x0,y0,x1,y1,col=DARK,lw=0.8):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=7,lw=lw,color=col,zorder=4))
Y0,H=8,54; X=[2,39,76,113,150]; Wb=[33,33,33,33,31]
for x,w,t in zip(X,Wb,[r'\textbf{1}\enspace Reference pairs',r'\textbf{2}\enspace Pair-block model',r'\textbf{3}\enspace Whole-film Hamiltonian',r'\textbf{4}\enspace Certificate',r'\textbf{5}\enspace Targeted TDDFT']): box(x,Y0,w,H,t)
img('i_crys.png',4,35,29); img('i_mono.png',8,23,21)
lines(4,19.5,[r'10 crystal pairs, 4 monomers',r'TDDFT (CAM-B3LYP)',r'projection diabatization'])
ax.imshow(M,extent=(45,67,22.5,44.5),cmap=cm,vmin=-0.5,vmax=4.5,zorder=3,interpolation='nearest')
ax.add_patch(Rectangle((45,22.5),22,22,fill=False,lw=0.4,ec='#555',zorder=4))
for k,(c,t) in enumerate(((BLUE,'site'),(SKY,'$J$'),(SAFF,'LE--CT'),(CRIM,'CT'))):
    xs=[42,49,54.5,63.5][k]; ax.add_patch(Rectangle((xs,47.2),1.8,1.8,color=c,zorder=3)); ax.text(xs+2.3,48.1,t,fontsize=5.4,va='center',zorder=3)
lines(41,19.5,[r'every element predicted',r'with a worst-case bar $\varepsilon_{ij}$',r'(couplings 6.3\,meV rms)'])
img('i_film.png',82,18.5,21)
lines(78,19.5-0.0,[],)
lines(78,17.8,[r'4\,000 molecules, 16\,455 pairs',r'40\,910 LE and CT states'],)
for k,(e,b) in enumerate([(0.22,0.12),(0.40,0.13),(0.55,0.10),(0.70,0.13)]):
    x=120+5.6*k; yb=23+e*23
    ax.add_patch(Rectangle((x,yb-b*23),3.8,2*b*23,color=SKY,alpha=0.55,lw=0,zorder=3)); ax.plot([x,x+3.8],[yb,yb],color=BLUE,lw=1.3,zorder=4)
ax.add_patch(FancyArrowPatch((117,22),(117,47),arrowstyle='-|>',mutation_scale=5,lw=0.5,color='#444',zorder=3)); ax.text(116,46,r'$E$',fontsize=6,ha='right',va='top')
lines(115,19.5,[r'$|E_k-\tilde E_k|\le\sum_{ij}|x_{ki}||x_{kj}|\,\varepsilon_{ij}$',r'split into pair contributions',r'that rank all 16\,455 pairs'])
img('i_pair1.png',152,30,27)
lines(152,19.5,[r'compute the top-ranked pair,',r'insert its block, repeat',r'(14 runs, 35 GPU h)'])
for xa,xb in ((35.6,38.6),(72.6,75.6),(109.6,112.6),(146.6,149.6)): arrow(xa,Y0+H/2,xb,Y0+H/2)
ax.plot([165.5,165.5,56,56],[Y0-0.3,Y0-3.2,Y0-3.2,Y0-0.3],color=BLUE,lw=0.8,zorder=2)
arrow(56,Y0-2.0,56,Y0-0.3,col=BLUE)
ax.text(110,Y0-4.2,r'each computed pair contracts the bound',fontsize=6,ha='center',va='top',color=BLUE)
save(fig,'fig1_ceps_overview')
print(len(mols),len(pp),dim)
