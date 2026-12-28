import sys, numpy as np, pickle
codedir, refdir, featp, sheet = sys.argv[1:5]
sys.path.insert(0, codedir); import exciton_pairs as ep
from pyscf import gto
F, G = pickle.load(open(featp, 'rb')); mols, pairs = pickle.load(open(sheet, 'rb'))
ref = {n: dict(np.load(f'{refdir}/ref_mono_{n}rings.npz')) for n in (4, 5)}
BOHR = 0.52917721
for m in (next(i for i in range(100) if mols[i]['n_rings'] == 5), next(i for i in range(100) if mols[i]['n_rings'] == 4)):
    d = ep.rotate_monomer(ref[mols[m]['n_rings']], mols[m], '6-31g'); mol = gto.M(atom=ep.atoms_of(mols, [m]), basis='6-31g', unit='Angstrom', verbose=0)
    occ = np.asarray(d['occ'], bool); C = d['C']; Co = C[:, occ]; Cv = C[:, ~occ][:, :d['X'].shape[2]]
    dip = mol.intor('int1e_r')
    for s, q in ((0, G[m]['qt']), (1, G[m]['qt1'])):
        T = np.sqrt(2) * Co @ d['X'][s] @ Cv.T
        mu_exact = -np.einsum('xij,ij->x', dip, T)
        mu_q = -(q[:, None] * (G[m]['xyz'] / BOHR)).sum(0)
        print(mols[m]['n_rings'], 'rings LE%d |mu| exact %.3f au, from transition charges %.3f au, ratio^2 %.3f' % (s, np.linalg.norm(mu_exact), np.linalg.norm(mu_q), (np.linalg.norm(mu_exact) / max(np.linalg.norm(mu_q), 1e-9)) ** 2))
# J/Jc of TDDFT training pairs vs distance
import glob
bl = {}
for f in glob.glob('/home/user/x/**/pair_*.npz', recursive=True):
    n = f.split('/')[-1]; bl[(int(n[5:9]), int(n[10:14]))] = np.load(f)['H'] * 27211.386
pid = {(p['i'], p['j']): p for p in pairs}
for k in sorted(bl, key=lambda k: -pid[k]['dcom'])[:8]:
    print(k, 'COM %.2f A  J %.1f  Jc %.1f  ratio %.2f  ShhSll %.1e' % (pid[k]['dcom'], bl[k][0, 2], F[k]['Jc'], bl[k][0, 2] / F[k]['Jc'], F[k]['Shh'] * F[k]['Sll']))
