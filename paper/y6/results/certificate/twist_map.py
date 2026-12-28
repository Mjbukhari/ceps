import numpy as np, json, sys, networkx as nx
sys.path.insert(0,'/home/user/cheap'); from gfn_tools import gfn, opt; from mapping import g; from torsion_helpers import dihedral
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
a=P['molecules']['1']; S=[s for s,_ in a]; X=np.array([x for s,x in a])
Xo=opt(S,X,400); np.save('/home/user/cheap/mol1_gfn2_opt.npy',Xo)
G=g(S,Xo); ring=set(x for c in nx.cycle_basis(G) for x in c)
vin=[i for i in range(len(S)) if S[i]=='C' and i not in ring and sum(S[j]=='H' for j in G[i])==1 and sum(S[j]!='H' for j in G[i])==2]
links=[]
for c in vin:
    hv=[j for j in G[c] if S[j]!='H']; b=[j for j in hv if any(S[k]=='S' for k in G[j])][0]; d=[j for j in hv if j!=b][0]; s=[k for k in G[b] if S[k]=='S'][0]
    H=G.copy(); H.remove_edge(b,c); side=nx.node_connected_component(H,c)   # vinyl + end group side
    links.append(((s,b,c,d),sorted(side)))
print('links',[l[0] for l in links],'end-group atoms',[len(l[1]) for l in links])
g0=gfn(S,Xo); print('relaxed gap %.3f, dihedrals'%g0,[round(dihedral(Xo,l[0]),1) for l in links])
def rot(X,axis_a,axis_b,idx,ang):
    u=X[axis_b]-X[axis_a]; u/=np.linalg.norm(u); th=np.radians(ang)
    K=np.array([[0,-u[2],u[1]],[u[2],0,-u[0]],[-u[1],u[0],0]]); R=np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
    Y=X.copy(); Y[idx]=(X[idx]-X[axis_b])@R.T+X[axis_b]; return Y
out=[]
for ang in (0,10,20,30,40,50,60):
    gs=[gfn(S,rot(Xo,l[0][1],l[0][2],l[1],ang)) for l in links]; out.append([ang]+gs); print(ang,np.round(np.array(gs)-g0,3),flush=True)
np.save('/home/user/cheap/twist_map.npy',np.array(out)); print('gap rise per end (eV):',np.round(np.array(out)[:,1:].mean(1)-g0,3))
