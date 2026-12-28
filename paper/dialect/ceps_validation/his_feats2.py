import sys, numpy as np, pickle
codedir, refdir, sheet, fpath = sys.argv[1:5]
sys.path.insert(0, codedir)
import exciton_pairs as ep
from pyscf import gto
mols, pairs = pickle.load(open(sheet, 'rb'))
F, G = pickle.load(open(fpath, 'rb'))
ref = {n: dict(np.load(f'{refdir}/ref_mono_{n}rings.npz')) for n in (4, 5)}
M = {}
for m in range(len(mols)):
    rec = mols[m]; d = ep.rotate_monomer(ref[rec['n_rings']], rec, '6-31g')
    occ = np.asarray(d['occ'], bool); C = d['C']; X = d['X']
    Co = C[:, occ]; Cv = C[:, ~occ][:, :X.shape[2]]
    M[m] = dict(Co=Co, Cv=Cv, X=X, h=Co.shape[1]-1, atoms=ep.atoms_of(mols, [m]))
for p in pairs:
    i, j = p['i'], p['j']; A, B = M[i], M[j]
    mol = gto.M(atom=A['atoms']+B['atoms'], basis='6-31g', unit='Angstrom', verbose=0)
    na = A['Co'].shape[0]; S = mol.intor('int1e_ovlp')[:na, na:]
    def feats(X_, Y_, Sxy):
        LY = Y_['Cv'][:, 0]; HY = Y_['Co'][:, Y_['h']]; out = {}
        for s in (0, 1):
            Xs = X_['X'][s]
            out[s] = (float(Xs[X_['h'], :] @ (X_['Cv'].T @ Sxy @ LY)), float(Xs[:, 0] @ (X_['Co'].T @ Sxy @ HY)))
        return out
    fa = feats(A, B, S); fb = feats(B, A, S.T)
    F[(i, j)]['eA'] = [fa[0][0], fa[1][0]]; F[(i, j)]['hA'] = [fa[0][1], fa[1][1]]
    F[(i, j)]['eB'] = [fb[0][0], fb[1][0]]; F[(i, j)]['hB'] = [fb[0][1], fb[1][1]]
pickle.dump((F, G), open(fpath, 'wb')); print('ok')
