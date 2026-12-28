"""Synthetic disordered LE/CT film Hamiltonians for testing the CEPS theory.
Molecules on a jittered cubic lattice (spacing 1), contacts = pairs closer than rc. Each molecule has 2 LE states,
each contact pair has 2 CT states (A+B-, A-B+). Energies in meV."""
import numpy as np, scipy.sparse as sp
def make_film(L, seed=0, rc=1.45, defect_frac=0.004, defect_shift=-550.0, ct_mean=2250., Jscale=40.):
    rng=np.random.default_rng(seed)
    g=np.stack(np.meshgrid(*[np.arange(L)]*3,indexing='ij'),-1).reshape(-1,3).astype(float)
    pos=g+rng.normal(0,0.12,g.shape); N=len(pos)
    from scipy.spatial import cKDTree
    pairs=np.array(sorted(cKDTree(pos).query_pairs(rc)))
    nle=2*N; nct=2*len(pairs); n=nle+nct
    site=np.empty(nle); site[0::2]=2100+rng.normal(0,45,N); site[1::2]=site[0::2]+230+rng.normal(0,30,N)
    defect=rng.random(N)<defect_frac; site[0::2][defect]+=defect_shift+rng.normal(0,60,defect.sum())
    rows,cols,vals,blk=[],[],[],[]
    def put(i,j,v,p):
        rows.append(i); cols.append(j); vals.append(v); blk.append(p)
    for i in range(nle): put(i,i,site[i],-1-(i//2))            # site element belongs to molecule block (negative id)
    for p,(a,b) in enumerate(pairs):
        d=np.linalg.norm(pos[a]-pos[b]); J=Jscale*rng.normal(1,0.4)/d**3
        for s in range(2):
            for t in range(2): put(2*a+s,2*b+t,J*(0.6 if s or t else 1.0),p)
        c1,c2=nle+2*p,nle+2*p+1
        put(c1,c1,ct_mean+rng.normal(0,120)+250*(d-1),p); put(c2,c2,ct_mean+rng.normal(0,120)+250*(d-1),p)
        for c in (c1,c2):
            for s in range(2):
                put(2*a+s,c,rng.normal(0,35)/d**2,p); put(2*b+s,c,rng.normal(0,35)/d**2,p)
    r,c,v,bk=map(np.array,(rows,cols,vals,blk))
    return dict(pos=pos,pairs=pairs,N=N,nle=nle,n=n,r=r,c=c,v=v,blk=bk,defect=defect)
def sym(n,r,c,v):
    A=sp.coo_matrix((v,(r,c)),shape=(n,n)).tocsr(); return (A+A.T-sp.diags(A.diagonal())).tocsr()
def mol_of(F,idx):
    """molecule(s) of a basis index: LE -> its molecule; CT -> both molecules of its pair"""
    if idx<F['nle']: return (idx//2,)
    p=(idx-F['nle'])//2; return tuple(F['pairs'][p])
