# Descriptors of his CEPS cheap model (same formulas as checks/feats.py) + his-gauge sign data.
import sys, numpy as np, pickle
codedir, refdir, sheet, out = sys.argv[1:5]
sys.path.insert(0, codedir)
import exciton_pairs as ep
from pyscf import gto
BOHR = 0.52917721
mols, pairs = pickle.load(open(sheet, 'rb'))
def kind(p): return ''.join(sorted('PT'[mols[x]['n_rings'] == 4] for x in (p['i'], p['j'])))
ref = {n: dict(np.load(f'{refdir}/ref_mono_{n}rings.npz')) for n in (4, 5)}
def mono(m):
    rec = mols[m]; d = ep.rotate_monomer(ref[rec['n_rings']], rec, '6-31g')
    atoms = ep.atoms_of(mols, [m]); mol = gto.M(atom=atoms, basis='6-31g', unit='Angstrom', verbose=0)
    S = mol.intor('int1e_ovlp'); C = d['C']; occ = d['occ']; h = int(d['homo'])
    lab = np.array([a[0] for a in mol.ao_labels(fmt=False)])
    def mull(Pm): return np.array([np.sum(np.diag(Pm @ S)[lab == a]) for a in range(mol.natm)])
    ch = C[:, h]; cl = C[:, h + 1]
    qh = mull(np.outer(ch, ch)); ql = mull(np.outer(cl, cl))
    P = 2 * C[:, occ] @ C[:, occ].T; q0 = mol.atom_charges() - mull(P)
    Co = C[:, occ]; Cv = C[:, ~occ][:, :d['X'].shape[2]]
    qts = []
    for k in range(2):
        X = d['X'][k]; T = np.sqrt(2) * Co @ X @ Cv.T; qts.append(mull(0.5 * (T + T.T)))
    X = d['X'][0]
    dq = mull(Cv @ (X.T @ X) @ Cv.T - Co @ (X @ X.T) @ Co.T)
    # p-normal coefficient of HOMO/LUMO on each carbon (sum of both 6-31G p shells)
    R, _ = ep.frame_rotation(rec); nrm = R[:, 2]
    aol = mol.ao_labels(fmt=False); nC = len(rec['C'])
    def pn(c):
        v = np.zeros(nC)
        for ia in range(nC):
            idx = [i for i, a in enumerate(aol) if a[0] == ia and a[2][-1] == 'p']
            for s in range(0, len(idx), 3):
                v[ia] += c[idx[s:s+3]] @ nrm
        return v
    return dict(C=C, h=h, qh=qh, ql=ql, q0=q0, qt=qts[0], qt1=qts[1], dq=dq, xyz=mol.atom_coords() * BOHR,
                nao=mol.nao, n=rec['n_rings'], atoms=atoms, pnH=pn(ch), pnL=pn(cl), nrm=nrm)
M = {m: mono(m) for m in range(len(mols))}
def coul(qa, xa, qb, xb):
    r = np.linalg.norm(xa[:, None] - xb[None], axis=-1) / BOHR
    return float(qa @ (1 / r) @ qb) * 27.211386 * 1000
F = {}
for p in pairs:
    i, j = p['i'], p['j']; A, B = M[i], M[j]
    mol = gto.M(atom=A['atoms'] + B['atoms'], basis='6-31g', unit='Angstrom', verbose=0)
    S = mol.intor('int1e_ovlp')[:A['nao'], A['nao']:]
    ha, la, hb, lb = A['C'][:, A['h']], A['C'][:, A['h']+1], B['C'][:, B['h']], B['C'][:, B['h']+1]
    F[(i, j)] = dict(Shh=ha@S@hb, Sll=la@S@lb, Shl=ha@S@lb, Slh=la@S@hb,
        Jc=coul(A['qt'], A['xyz'], B['qt'], B['xyz']),
        Vhe_AB=-coul(A['qh'], A['xyz'], B['ql'], B['xyz']), Vhe_BA=-coul(B['qh'], B['xyz'], A['ql'], A['xyz']),
        Vq_AB=coul(A['qh'], A['xyz'], B['q0'], B['xyz']) - coul(A['q0'], A['xyz'], B['ql'], B['xyz']),
        Vq_BA=coul(B['qh'], B['xyz'], A['q0'], A['xyz']) - coul(B['q0'], B['xyz'], A['ql'], A['xyz']),
        shA=coul(A['dq'], A['xyz'], B['q0'], B['xyz']), shB=coul(B['dq'], B['xyz'], A['q0'], A['xyz']),
        nA=A['n'], nB=B['n'], kind=kind(p), dall=p['dall'], dcom=p['dcom'])
G = {m: {k: M[m][k] for k in ('qt', 'qt1', 'pnH', 'pnL', 'nrm', 'xyz', 'n')} for m in M}
pickle.dump((F, G), open(out, 'wb')); print('done', len(F))
