import gemmi, numpy as np, networkx as nx, json, itertools, collections
b=gemmi.cif.read('/home/user/y6cif/y6.cif').sole_block()
st=gemmi.make_small_structure_from_block(b); cell=st.cell
ops=st.spacegroup.operations() if hasattr(st,'spacegroup') else gemmi.find_spacegroup_by_name('P -1').operations()
A=np.array(cell.orth.mat.tolist())
sym=[s.type_symbol for s in st.sites]; frac=np.array([[s.fract.x,s.fract.y,s.fract.z] for s in st.sites])
cov={'C':0.76,'H':0.31,'N':0.71,'O':0.66,'S':1.05,'F':0.57}
def bonds(X,S):
    D=np.linalg.norm(X[:,None]-X[None],axis=2); n=len(S); G=nx.Graph(); G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i+1,n):
            if D[i,j] < cov[S[i]]+cov[S[j]]+0.45: G.add_edge(i,j,d=D[i,j])
    return G
# asymmetric unit molecules: connect using minimal-image within a 3x3x3 neighbourhood
pts=[];S=[]
for i,f in enumerate(frac):
    for sh in itertools.product([-1,0,1],repeat=3):
        pts.append(f+np.array(sh)); S.append((i,sh))
P=np.array(pts)@A.T
# grow molecules from asym atoms
from scipy.spatial import cKDTree
T=cKDTree(P); sy=[sym[i] for i,_ in S]
G=nx.Graph()
for i,j in T.query_pairs(2.0):
    if np.linalg.norm(P[i]-P[j])<cov[sy[i]]+cov[sy[j]]+0.45: G.add_edge(i,j)
# pick components containing original-cell atoms with sh=(0,0,0), take one copy of each asym atom
seen=set(); mols=[]
for k,(i,sh) in enumerate(S):
    if sh!=(0,0,0) or i in seen: continue
    comp=nx.node_connected_component(G,k) if k in G else {k}
    idx={}
    for c in comp:
        a,_=S[c]
        if a not in idx: idx[a]=c
    seen|=set(idx); mols.append([idx[a] for a in sorted(idx)])
print("asym molecules:", [len(m) for m in mols], collections.Counter(sym))
mol_xyz=[(np.array([sy[c] for c in m]), P[m]) for m in mols]
np.save('/home/user/y6cif/asym.npy', np.array([dict(S=list(s),X=x) for s,x in mol_xyz],dtype=object), allow_pickle=True)
for s,x in mol_xyz: print(collections.Counter(s))
