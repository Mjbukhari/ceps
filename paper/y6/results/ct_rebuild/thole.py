"""Thole induced-dipole polarization (exponential damping, van Duijnen & Swart 1998 parameters)."""
import numpy as np
ALPHA={'H':0.514,'C':1.405,'N':1.105,'O':0.862,'F':0.444,'S':2.900}   # A^3
A_TH=2.1304; KE=14399.645   # e^2/A in meV
def polarization(X,sym,q,active):
    """Induction energy (meV) of charges q (on all atoms) polarizing the atoms flagged active.
    Charges act only on active atoms that are not the charge's own molecule if q is zero there; dipoles interact mutually (damped)."""
    al=np.array([ALPHA[s] for s in sym])[active]; Xa=X[active]; n=len(Xa)
    R=Xa[:,None,:]-X[None,:,:]; r=np.linalg.norm(R,axis=2); r[r<1e-9]=np.inf
    u=r/((al[:,None]*np.array([ALPHA[s] for s in sym])[None,:])**(1/6)); l3=1-np.exp(-A_TH*u**3)
    E0=np.einsum('ij,ijk->ik',l3*q[None,:]/r**3,R)                       # damped field of the charges (e/A^2)
    Rd=Xa[:,None,:]-Xa[None,:,:]; rd=np.linalg.norm(Rd,axis=2); np.fill_diagonal(rd,np.inf)
    ud=rd/((al[:,None]*al[None,:])**(1/6)); np.fill_diagonal(ud,1.0); e=np.exp(-A_TH*ud**3); l3d=1-e; l5d=1-(1+A_TH*ud**3)*e
    T=(3*l5d[:,:,None,None]*Rd[:,:,:,None]*Rd[:,:,None,:]/rd[:,:,None,None]**5 - l3d[:,:,None,None]*np.eye(3)/rd[:,:,None,None]**3)
    T=T.transpose(0,2,1,3).reshape(3*n,3*n)
    M=np.diag(np.repeat(1/al,3))-T
    mu=np.linalg.solve(M,E0.ravel())
    return -0.5*KE*mu@E0.ravel()
