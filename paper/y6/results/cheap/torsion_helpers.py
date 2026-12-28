import numpy as np
def dihedral(X,q):
    p0,p1,p2,p3=X[list(q)]; b0=p0-p1; b1=p2-p1; b1=b1/np.linalg.norm(b1); b2=p3-p2
    v=b0-b0@b1*b1; w=b2-b2@b1*b1; return np.degrees(np.arctan2(np.cross(b1,v)@w, v@w))
def dih_grad(X,q):
    gr=np.zeros((4,3)); h=1e-4
    for k in range(4):
        for x in range(3):
            Xp=X.copy(); Xp[q[k],x]+=h; Xm=X.copy(); Xm[q[k],x]-=h
            gr[k,x]=((dihedral(Xp,q)-dihedral(Xm,q)+180)%360-180)/(2*h)
    return gr
