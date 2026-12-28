import numpy as np, networkx as nx
from networkx.algorithms import isomorphism as iso
from scipy.spatial.distance import cdist
cov={'C':0.76,'H':0.31,'N':0.71,'O':0.66,'S':1.05,'F':0.57}
def g(S,X):
    G=nx.Graph(); D=cdist(X,X)
    for i in range(len(S)): G.add_node(i,e=S[i])
    for i in range(len(S)):
        for j in range(i+1,len(S)):
            if D[i,j]<cov[S[i]]+cov[S[j]]+0.45: G.add_edge(i,j)
    return G
def kabsch(P,Q,reflect=False):
    pc,qc=P.mean(0),Q.mean(0); H=(P-pc).T@(Q-qc); U,s,Vt=np.linalg.svd(H); d=1.0 if reflect else np.sign(np.linalg.det(Vt.T@U.T))
    Rm=Vt.T@np.diag([1,1,d])@U.T; return Rm,qc-Rm@pc
def rmsd(P,Q,reflect=False): Rm,t=kabsch(P,Q,reflect); return np.sqrt((((P@Rm.T+t)-Q)**2).sum(1).mean())
def map_to_ref(Sref,Xref,S,X):
    """perm p such that X[p] corresponds to Xref"""
    Gr,Gt=g(Sref,Xref),g(S,X); best=None
    for m in iso.GraphMatcher(Gr,Gt,node_match=lambda a,b:a['e']==b['e']).isomorphisms_iter():
        p=np.array([m[i] for i in range(len(Sref))]); r=rmsd(Xref,X[p],reflect=True)
        if best is None or r<best[0]: best=(r,p)
    return best
