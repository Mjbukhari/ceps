# canonical per-molecule geometry, matched atom order to reference M1, best rigid fit
import sys, os, re, numpy as np, pickle
from scipy.optimize import linear_sum_assignment
root=sys.argv[1]; L=66.92; mols={}
for d in sorted(os.listdir(root)):
    m=re.match(r'Dimer(\d+)_M(\d+)_M(\d+)$',d)
    if not m: continue
    k,a,b=map(int,m.groups())
    for sub,mi in (('m1',a),('m2',b)):
        if mi in mols: continue
        Ls=open(os.path.join(root,d,sub,'geometry.xyz')).read().split('\n')
        at=[l.split() for l in Ls if len(l.split())==4 and not l.startswith('#')]
        mols[mi]=(np.array([x[0] for x in at]),np.array([[float(v) for v in x[1:]] for x in at]))
def frame(s,x):
    c=x[s=='C']; cen=c.mean(0); w,V=np.linalg.eigh(np.cov((c-cen).T)); V=V[:,::-1]
    if np.linalg.det(V)<0: V[:,2]*=-1
    return cen,V
s0,x0=mols[1]; c0,V0=frame(s0,x0); y0=(x0-c0)@V0
out={}
rmsl=[]
for mi,(s,x) in mols.items():
    c,V=frame(s,x); best=None
    for f in ([1,1,1],[-1,-1,1],[-1,1,-1],[1,-1,-1]):
        y=(x-c)@(V*np.array(f)); perm=np.zeros(len(s),int)
        for el in ('C','H'):
            i0=np.where(s0==el)[0]; i1=np.where(s==el)[0]
            D=((y0[i0,None]-y[None,i1])**2).sum(-1); r,cc=linear_sum_assignment(D); perm[i0[r]]=i1[cc]
        xm=x[perm]
        # Kabsch of reference y0 onto xm
        A=y0-y0.mean(0); B=xm-xm.mean(0); U,_,Vt=np.linalg.svd(B.T@A); D3=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D3@Vt
        rms=np.sqrt(((A@R.T-B)**2).sum(1).mean())
        if best is None or rms<best[0]: best=(rms,perm,R,xm.mean(0)-y0.mean(0)@R.T)
    rms,perm,R,t=best; rmsl.append(rms)
    out[mi]=dict(xyz=x[perm],fit=y0@R.T+t,R=R,t=t,rms=rms,com=x[perm].mean(0))
r=np.array(rmsl); print('rigid-fit rms A: min %.4f median %.4f max %.4f'%(r.min(),np.median(r),r.max()))
pickle.dump(dict(sym=s0,ref=y0,mols=out,L=L),open(sys.argv[2],'wb'))
