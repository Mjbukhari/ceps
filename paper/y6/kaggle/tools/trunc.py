import numpy as np, networkx as nx, collections, json, gemmi, itertools
cov={'C':0.76,'H':0.31,'N':0.71,'O':0.66,'S':1.05,'F':0.57}
def graph(S,X):
    G=nx.Graph(); G.add_nodes_from(range(len(S)))
    D=np.linalg.norm(X[:,None]-X[None],axis=2)
    for i in range(len(S)):
        for j in range(i+1,len(S)):
            if D[i,j]<cov[S[i]]+cov[S[j]]+0.45: G.add_edge(i,j,d=D[i,j])
    return G
def truncate(S,X):
    S=list(S); G=graph(S,X)
    heavy=[i for i in range(len(S)) if S[i]!='H']
    H=G.subgraph(heavy).copy()
    ring=set(a for c in nx.cycle_basis(H) for a in c)
    rest=G.subgraph([i for i in heavy if i not in ring])
    alkyl=set(); alpha=[]
    for comp in nx.connected_components(rest):
        if not all(S[i]=='C' for i in comp): continue
        rb=[(i,j) for i in comp for j in G[i] if j in ring]
        if len(rb)!=1: continue
        alkyl|=set(comp); alpha.append(rb[0][0])
    keep=[i for i in heavy if i not in alkyl or i in alpha]
    # H on kept non-alkyl atoms stay; H on alkyls go; alpha gets 3 new H
    keepH=[i for i in range(len(S)) if S[i]=='H' and all(j in keep and j not in alpha for j in G[i])]
    X=X.copy()
    for h in keepH:
        p=[j for j in G[h]][0]; u=X[h]-X[p]; X[h]=X[p]+1.08*u/np.linalg.norm(u)
    outS=[S[i] for i in keep+keepH]; outX=[X[i] for i in keep+keepH]
    for a in alpha:
        par=[j for j in G[a] if j in keep and j!=a][0]
        u=X[a]-X[par]; u/=np.linalg.norm(u)
        t=np.cross(u,[1,0,0]); 
        if np.linalg.norm(t)<0.1: t=np.cross(u,[0,1,0])
        t/=np.linalg.norm(t); w=np.cross(u,t)
        for k in range(3):
            ang=2*np.pi*k/3
            d=u*np.cos(np.radians(180-109.47))*-1  # component along u
            v=-np.cos(np.radians(109.47))*u + np.sin(np.radians(109.47))*(np.cos(ang)*t+np.sin(ang)*w)
            outS.append('H'); outX.append(X[a]+1.09*v)
    return outS, np.array(outX), len(alpha)
if __name__=='__main__':
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mols=np.load('/home/user/y6cif/asym.npy',allow_pickle=True)
    for m in mols:
        s,x,na=truncate(m['S'],np.array(m['X'])); print(collections.Counter(s), 'alpha',na)
        # check H-H / H-heavy clashes
        D=np.linalg.norm(x[:,None]-x[None],axis=2)+np.eye(len(s))*9
        print(' min dist', D.min().round(2))
