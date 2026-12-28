import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Circle
import matplotlib.colors as mc
def rot(ax_deg, el_deg):
    a,e=np.radians(ax_deg),np.radians(el_deg)
    Rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    return Rx@Rz
def bonds(C,H):
    b=[]
    d=np.linalg.norm(C[:,None]-C[None],axis=2)
    for i,j in zip(*np.where(np.triu(d<1.65,1))): b.append((C[i],C[j],'C'))
    if H is not None and len(H):
        dh=np.linalg.norm(C[:,None]-H[None],axis=2)
        for i,j in zip(*np.where(dh<1.2)): b.append((C[i],H[j],'H'))
    return b
def lighten(c,f):
    c=np.array(mc.to_rgb(c)); return tuple(c+(1-c)*f)
def darken(c,f):
    c=np.array(mc.to_rgb(c)); return tuple(c*(1-f))
def draw(ax,mols,R,rC=0.34,rH=0.20,lw=0.8,hyd=True,zrange=None):
    """mols: list of dict(C,H,color,alpha,scale). Depth-sorted ball and stick."""
    items=[]
    allz=np.concatenate([ (m['C']@R.T)[:,2] for m in mols])
    z0,z1=(allz.min(),allz.max()) if zrange is None else zrange
    def depth(z): return (z-z0)/(z1-z0+1e-9)
    for m in mols:
        col=m['color']; al=m.get('alpha',1.0); s=m.get('scale',1.0)
        C=m['C']@R.T; H=(m['H']@R.T) if (hyd and m.get('H') is not None) else None
        for p,q,t in bonds(C,H):
            z=(p[2]+q[2])/2; f=depth(z)
            c=lighten(col,0.55*(1-f)) if t=='C' else lighten('#bbbbbb',0.4*(1-f))
            items.append((z-0.01,'L',(p[:2],q[:2]),c,al,lw*s*(1 if t=='C' else 0.7)))
        for x in C:
            f=depth(x[2]); items.append((x[2],'C',x[:2],lighten(col,0.55*(1-f)),al,rC*s))
        if H is not None:
            for x in H:
                f=depth(x[2]); items.append((x[2],'C',x[:2],lighten('#e6e6e6',0.3*(1-f)),al,rH*s))
    items.sort(key=lambda t:t[0])
    for z,k,g,c,al,s in items:
        if k=='L':
            ax.plot([g[0][0],g[1][0]],[g[0][1],g[1][1]],color=c,alpha=al,lw=s,solid_capstyle='round',zorder=1)
        else:
            ax.add_patch(Circle(g,s,facecolor=c,edgecolor=darken(c,0.35),lw=0.25,alpha=al,zorder=1))
    ax.set_aspect('equal'); ax.axis('off')
