"""Full Y6 on every crystal site of an NA x NB x NC supercell. Core (ring system, cyano, carbonyl, F, alpha C and
core H) from the crystal; each side chain taken from one of 40 conformers, attached by the local ring frame,
choosing per chain the conformer with the fewest clashes (periodic images included)."""
import sys, json, itertools, numpy as np, networkx as nx
from rdkit import Chem
from scipy.spatial import cKDTree
from networkx.algorithms import isomorphism as iso
sys.path.insert(0,'/home/user/y6s'); from trunc import graph
NA,NB,NC=[int(x) for x in sys.argv[1:4]]; out=sys.argv[4]
c=json.load(open('/home/user/y6cif/crystal_dimers.json')); A=np.array(c['A'])
full=Chem.MolFromMolFile('/home/user/film/y6_full_conf.sdf', removeHs=False)
Zf=[a.GetSymbol() for a in full.GetAtoms()]; CONFS=np.load('/home/user/film/confs.npy')
Gf=nx.Graph([(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in full.GetBonds()])
heavy=[i for i,s in enumerate(Zf) if s!='H']
ring=set(a for r in full.GetRingInfo().AtomRings() for a in r)
rest=Gf.subgraph([i for i in heavy if i not in ring])
chains=[]   # (alpha, ring atom, chain atoms incl. H, excluding alpha)
alkyl=set()
for comp in nx.connected_components(rest):
    if not all(Zf[i]=='C' for i in comp): continue
    rb=[(i,j) for i in comp for j in Gf[i] if j in ring]
    if len(rb)!=1: continue
    a,r=rb[0]; alkyl|=set(comp)
    atoms=set(comp)-{a}; atoms|={h for k in comp for h in Gf[k] if Zf[h]=='H'}
    chains.append((a,r,sorted(atoms)))
core=[i for i in heavy if i not in alkyl or i in [ch[0] for ch in chains]]
coreH=[i for i in range(len(Zf)) if Zf[i]=='H' and list(Gf[i])[0] in core and list(Gf[i])[0] not in [ch[0] for ch in chains]]
Gq=nx.Graph(Gf.subgraph(core))
for i in core: Gq.nodes[i]['e']=Zf[i]
sites=[]
for na,nb,nc in itertools.product(range(NA),range(NB),range(NC)):
    for m in c['base']:
        S=m['S']; X=(np.array(m['F'])+np.array([na,nb,nc]))@A.T
        h=[i for i,s in enumerate(S) if s!='H']; G=graph([S[i] for i in h], X[h])
        for k,i in enumerate(h): G.nodes[k]['e']=S[i]
        mp=next(iso.GraphMatcher(Gq,G,node_match=lambda a,b:a['e']==b['e']).isomorphisms_iter())
        Y=np.zeros((len(Zf),3)); 
        for q,k in mp.items(): Y[q]=X[h[k]]
        # core H: crystal H bonded to the mapped heavy atom (non-alpha)
        Hs=[i for i,s in enumerate(S) if s=='H']; T=cKDTree(X[Hs])
        for hq in coreH:
            p=list(Gf[hq])[0]; _,j=T.query(Y[p]); Y[hq]=X[Hs[j]]
        sites.append(Y)
box=(A@np.diag([NA,NB,NC])).T          # rows = box vectors
imgs=np.array([np.array(t)@box for t in itertools.product([-1,0,1],repeat=3)])
corepts=np.vstack([Y[core+coreH] for Y in sites]); corepts=np.vstack([corepts+t for t in imgs])
tree_core=cKDTree(corepts); placed=[]
def kabsch(P,Q):
    Pc,Qc=P.mean(0),Q.mean(0); U,s,Vt=np.linalg.svd((P-Pc).T@(Q-Qc)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); return U@D@Vt,Pc,Qc
tot=0
for si,Y in enumerate(sites):
    for a,r,atoms in chains:
        frame=[r,a]+[n for n in Gf[r] if n in core and n!=a][:2]
        best=None; bs=1e9
        for C0 in CONFS:
            R,Pc,Qc=kabsch(C0[frame],Y[frame]); Z=(C0[atoms]-Pc)@R+Qc
            d,_=tree_core.query(Z); sc=np.sum(np.clip(2.5-d,0,None)**2)
            if placed:
                d2,_=tp.query(Z); sc+=np.sum(np.clip(2.5-d2,0,None)**2)
            if sc<bs: bs,best=sc,Z
        Y[atoms]=best; tot+=bs
        placed.append(best); allp=np.vstack(placed); tp=cKDTree(np.vstack([allp+t for t in imgs]))
    print(si,'clash so far',round(tot,1),flush=True)
np.savez(out, X=np.array(sites), Z=np.array(Zf), core=np.array(core), box=box)
