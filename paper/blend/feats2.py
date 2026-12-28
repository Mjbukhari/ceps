import sys, numpy as np, pickle
sys.path.insert(0,'/home/user/work/code')
import exciton_pairs as ep
from pyscf import gto
from load import mols, pairs
ref={n:dict(np.load(f'/tmp/zipdata/11/out/ref_mono_{n}rings.npz')) for n in (4,5)}
M={}
for m in range(len(mols)):
    rec=mols[m]; d=ep.rotate_monomer(ref[rec['n_rings']],rec,'6-31g')
    occ=np.asarray(d['occ'],bool); C=d['C']; X=d['X']
    Co=C[:,occ]; Cv=C[:,~occ][:,:X.shape[2]]
    M[m]=dict(Co=Co,Cv=Cv,X=X,h=Co.shape[1]-1,atoms=ep.atoms_of(mols,[m]))
F=pickle.load(open('/home/user/work/code/feats.pkl','rb'))
for p in pairs:
    i,j=p['i'],p['j']; A,B=M[i],M[j]
    mol=gto.M(atom=A['atoms']+B['atoms'],basis='6-31g',unit='Angstrom',verbose=0)
    na=A['Co'].shape[0]; S=mol.intor('int1e_ovlp')[:na,na:]
    def feats(X_,Y_,Sxy):
        # Sxy: AO overlap rows X, cols Y
        LY=Y_['Cv'][:,0]; HY=Y_['Co'][:,Y_['h']]
        out={}
        for s in (0,1):
            Xs=X_['X'][s]
            e=Xs[X_['h'],:]@(X_['Cv'].T@Sxy@LY)        # electron to Y's LUMO, hole stays on X's HOMO  -> CT X+Y-
            h=Xs[:,0]@(X_['Co'].T@Sxy@HY)                # hole to Y's HOMO, electron stays on X's LUMO -> CT X-Y+
            out[s]=(float(e),float(h))
        return out
    fa=feats(A,B,S); fb=feats(B,A,S.T)
    F[(i,j)]['eA']=[fa[0][0],fa[1][0]]; F[(i,j)]['hA']=[fa[0][1],fa[1][1]]
    F[(i,j)]['eB']=[fb[0][0],fb[1][0]]; F[(i,j)]['hB']=[fb[0][1],fb[1][1]]
pickle.dump(F,open('/home/user/work/code/feats.pkl','wb')); print('ok')
