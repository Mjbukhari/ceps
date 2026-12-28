import numpy as np, networkx as nx
F=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0004ps.npz'); X=F['X']; box=F['box']
x0=X[0]; d=np.linalg.norm(x0[:,None]-x0[None],axis=-1)
nb=(d<1.75)&(d>0.1)
ds=np.sort(d,1); isH=(ds[:,1]<1.13)&(ds[:,2]>1.6)
heavy=np.where(~isH)[0]
heavyset=set(heavy.tolist()); nb2=(d<1.95)&(d>0.1)
G=nx.Graph(); 
for i in heavy:
    for j in heavy:
        if j>i and nb2[i,j]: G.add_edge(i,j)
ring=set(a for c in nx.cycle_basis(G) for a in c)
core=np.array(sorted(ring)); print('atoms',len(x0),'H',isH.sum(),'heavy',len(heavy),'ring atoms',len(core))
bonds=np.array([(i,j) for i,j in G.edges()])
com=X[:,core].mean(1)
np.savez('prep.npz',com=com,core=core,heavy=heavy,bonds=bonds,box=box)
