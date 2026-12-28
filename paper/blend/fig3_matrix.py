import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
from load import *
import matplotlib.pyplot as plt, numpy as np, itertools
from matplotlib.patches import Rectangle, FancyBboxPatch
C_LE='#8CC084'; C_J='#D7ECC9'; C_CT='#7FBBDD'; C_E='#CFE6F5'; C_H='#F6D3C6'; C_AP='#E3E3E3'
fig=plt.figure(figsize=(SC1,5.0))
# (a) pair block lower triangle, Ren style
ax=fig.add_axes([0.0,0.60,0.58,0.37]); ax.axis('off')
st=[r'\mathrm{LE}^{A}',r'\mathrm{LE}^{B}',r'\mathrm{CT}^{A\to B}',r'\mathrm{CT}^{B\to A}']
cells={(0,0):(r'\varepsilon^{A}',C_LE),(1,1):(r'\varepsilon^{B}',C_LE),(1,0):(r'J^{AB}',C_J),
 (2,0):(r'V^{e}_{A\to B}',C_E),(2,1):(r'V^{h}_{A\to B}',C_H),(3,0):(r'V^{h}_{B\to A}',C_H),(3,1):(r'V^{e}_{B\to A}',C_E),
 (2,2):(r'E_{\mathrm{CT}}^{A\to B}',C_CT),(3,3):(r'E_{\mathrm{CT}}^{B\to A}',C_CT),(3,2):(r'V_{\mathrm{CT}}',C_AP)}
W,H=1.3,0.8
for (r,c),(t,col) in cells.items():
    x=c*W; y=-r*H
    ax.add_patch(Rectangle((x,y),W*0.97,H*0.94,fc=col if col else 'white',ec='none'))
    ax.text(x+W*0.485,y+H*0.47,'$'+t+'$',ha='center',va='center',fontsize=8)
for i,s in enumerate(st):
    ax.text(-0.12,-i*H+H*0.47,r'$\langle\Psi_{%s}|$'%s,ha='right',va='center',fontsize=7.5)
    ax.text(i*W+W*0.485,-3*H-0.25,r'$|\Psi_{%s}\rangle$'%s,ha='center',va='top',fontsize=7.5)
ax.set_xlim(-1.9,5.4); ax.set_ylim(-3.2,1.0)
# legend box like Ren
lg=fig.add_axes([0.6,0.66,0.39,0.28]); lg.axis('off'); lg.set_xlim(0,1); lg.set_ylim(0,1)
lg.add_patch(Rectangle((0,0),1,1,fill=False,ec='#333',lw=0.6))
items=[(C_LE,r'site model: type, neighbour terms'),(C_J,r'$J$ model: transition charges $J^{c}$'),(C_E,r'electron transfer: $S_{ll}$'),(C_H,r'hole transfer: $S_{hh}$'),(C_CT,r'CT model: $V_{he}$, $V_q$'),(C_AP,r'derived: $S_{hh}S_{ll}$ (CT--CT)')]
for k,(c,t) in enumerate(items):
    y=0.87-k*0.15; lg.add_patch(Rectangle((0.04,y-0.05),0.1,0.1,fc=c,ec='none')); lg.text(0.18,y,t,va='center',fontsize=6.6)
fig.text(0.01,0.975,r'\textbf{(a)}',fontsize=9,va='top')
# (b) trimer from the blend: pick a triangle with a TDDFT pair
P=set((p['i'],p['j']) for p in pairs)
best=None
for a,b,c in itertools.combinations(range(100),3):
    tri=[(a,b),(a,c),(b,c)]
    if all(t in P for t in tri):
        nT=sum(t in blocks for t in tri)
        if nT>=1 and (best is None or nT>best[1]): best=((a,b,c),nT)
(a,b,c),_=best
mol=[a,b,c]; TRI=(a,b,c); L='ABC'
ax2=fig.add_axes([0.0,0.0,1.0,0.56]); ax2.axis('off')
states=[('LE',i) for i in range(3)]+[('CT',i,j) for i in range(3) for j in range(3) if i<j]+[('CT',j,i) for i in range(3) for j in range(3) if i<j]
order=[('LE',0),('LE',1),('LE',2),('CT',0,1),('CT',1,0),('CT',0,2),('CT',2,0),('CT',1,2),('CT',2,1)]
def lab(s): return r'\mathrm{LE}^{%s}'%L[s[1]] if s[0]=='LE' else r'\mathrm{CT}^{%s\to %s}'%(L[s[1]],L[s[2]])
def src(pair):
    k=tuple(sorted((mol[pair[0]],mol[pair[1]])))
    return 'T' if k in blocks else 'M'
W2,H2=1.0,0.62
for r,sr in enumerate(order):
    for cc,sc in enumerate(order):
        if cc>r: continue
        if sr[0]=='LE' and sc[0]=='LE':
            if r==cc: t,col=r'\varepsilon^{%s}'%L[sr[1]],'#F2D27A'
            else: pr=(sc[1],sr[1]); t,col=r'J^{%s%s}'%(L[pr[0]],L[pr[1]]),('#5BA678' if src(pr)=='T' else '#C9D3DC')
        elif sr[0]=='CT' and sc[0]=='CT':
            if r==cc: pr=(sr[1],sr[2]); t,col=r'E_{\mathrm{CT}}^{%s\to %s}'%(L[sr[1]],L[sr[2]]),('#5BA678' if src(pr)=='T' else '#C9D3DC')
            elif {sr[1],sr[2]}=={sc[1],sc[2]}: pr=(sc[1],sc[2]); t,col=r'V_{\mathrm{CT}}',('#5BA678' if src(pr)=='T' else '#C9D3DC')
            else: t,col='0',None
        else:
            s_ct=sr if sr[0]=='CT' else sc; s_le=sc if sc[0]=='LE' else sr
            if s_le[1] in (s_ct[1],s_ct[2]):
                pr=(s_ct[1],s_ct[2]); t=r'V^{%s}_{%s\to %s}'%('e' if s_le[1]==s_ct[1] else 'h',L[s_ct[1]],L[s_ct[2]]); col='#5BA678' if src(pr)=='T' else '#C9D3DC'
            else: t,col='0',None
        x=cc*W2; y=-r*H2
        ax2.add_patch(Rectangle((x,y),W2*0.96,H2*0.92,fc=col if col else 'white',ec='none',alpha=0.85 if col=='#5BA678' else 1))
        ax2.text(x+W2*0.48,y+H2*0.46,'$'+t+'$',ha='center',va='center',fontsize=6.0,color='white' if col=='#5BA678' else '#222')
for i,s in enumerate(order):
    ax2.text(-0.08,-i*H2+H2*0.46,'$'+lab(s)+'$',ha='right',va='center',fontsize=6.5)
    ax2.text(i*W2+W2*0.48,-8*H2-0.15,'$'+lab(s)+'$',ha='center',va='top',fontsize=6.5,rotation=0)
ax2.set_xlim(-1.4,12.5); ax2.set_ylim(-5.6,0.8)
lg2=ax2.inset_axes([0.70,0.55,0.28,0.38]); lg2.axis('off'); lg2.set_xlim(0,1); lg2.set_ylim(0,1)
lg2.add_patch(Rectangle((0,0),1,1,fill=False,ec='#333',lw=0.6))
pr_lab=lambda x,y: f'{L[x]}{L[y]} = molecules {mol[x]}--{mol[y]}'
for k,(c,t) in enumerate([('#5BA678','TDDFT pair block'),('#C9D3DC','cheap-model pair block'),('#F2D27A','monomer site energy'),('white','zero (no pair term)')]):
    y=0.85-k*0.2; lg2.add_patch(Rectangle((0.05,y-0.06),0.12,0.12,fc=c,ec='#999' if c=='white' else 'none',lw=0.5)); lg2.text(0.22,y,t,va='center',fontsize=6.4)
tdd=[f'{L[x]}{L[y]}' for x,y in [(0,1),(0,2),(1,2)] if src((x,y))=='T']
ax2.text(8.85,-0.55*H2*8,f'molecules {TRI[0]}, {TRI[1]}, {TRI[2]} of the blend'+'\n'+'TDDFT pairs: '+', '.join(tdd),fontsize=6.5,va='top')
fig.text(0.01,0.565,r'\textbf{(b)}',fontsize=9,va='top')
save(fig,'fig3_matrix')
print(best)
