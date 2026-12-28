import sys, glob, pickle, numpy as np
run, xdir = sys.argv[1], sys.argv[2]
HA = 27211.386
H = np.load(run + '/exciton_hamiltonian.npy') * HA
lab = [l.split() for l in open(run + '/exciton_basis.txt') if not l.startswith('#')]
mols, pairs = pickle.load(open(run + '/sheet.pkl', 'rb'))
N = len(mols); nle = 2
ct = {(int(l[2]), int(l[3])): int(l[0]) for l in lab if l[1] == 'CT' and l[4] == '0'}
def g(i, j): return [2*i, 2*i+1, 2*j, 2*j+1, ct[(i, j)], ct[(j, i)]]
# --- 1. DIALECT pair blocks vs TDDFT pair blocks
files = {}
for f in glob.glob(xdir + '/**/pair_*.npz', recursive=True):
    n = f.split('/')[-1]; files[(int(n[5:9]), int(n[10:14]))] = f
names = ['J00','J01','J10','J11','LE-CT','CT diag','LE diag']
rows = []
for (i, j), f in sorted(files.items()):
    T = np.load(f)['H'] * HA; D = H[np.ix_(g(i, j), g(i, j))]
    rows.append((T, D))
def stats(sel, lbl):
    t = np.array([abs(T[r, c]) for T, D in rows for r, c in sel]); d = np.array([abs(D[r, c]) for T, D in rows for r, c in sel])
    print(f'{lbl:10s} TDDFT |x| median {np.median(t):8.1f} max {t.max():8.1f} | DIALECT median {np.median(d):8.1f} max {d.max():8.1f} | corr {np.corrcoef(t, d)[0,1]:.2f}')
stats([(0,2)], 'J (LE0-LE0)')
stats([(r, c) for r in (0, 2) for c in (4, 5)], 'LE0-CT')
stats([(4,4),(5,5)], 'CT energy')
stats([(0,0),(2,2)], 'LE0 site')
stats([(4,5)], 'CTab-CTba')
stats([(0,1),(2,3)], 'LE0-LE1 mol')
# --- 2. CEPS structural approximation on the DIALECT Hamiltonian
keep = list(range(2*N))
for p in pairs: keep += [ct[(p['i'], p['j'])], ct[(p['j'], p['i'])]]
Hk = H[np.ix_(keep, keep)].copy()
w_full = np.linalg.eigvalsh(H)[:6]
w_cut = np.linalg.eigvalsh(Hk)[:6]
# pair-block assembly: also zero CT-CT couplings between different pairs and LE-CT outside the pair
Hp = Hk.copy(); idx = {k: n for n, k in enumerate(keep)}
inv = {v: k for k, v in ct.items()}
for a_ in range(len(keep)):
    for b_ in range(len(keep)):
        A, B = keep[a_], keep[b_]
        if A in inv and B in inv:
            if set(inv[A]) != set(inv[B]): Hp[a_, b_] = 0
        elif A in inv or B in inv:
            c, l = (A, B) if A in inv else (B, A)
            if l // 2 not in inv[c]: Hp[a_, b_] = 0
w_pair = np.linalg.eigvalsh(Hp)[:6]
w_fren = np.linalg.eigvalsh(H[:2*N, :2*N])[:6]
print('dim full', H.shape[0], 'CEPS pair-block dim', Hp.shape[0])
print('lowest 6 full DIALECT (meV)  ', np.round(w_full, 1))
print('CT only on 341 pairs         ', np.round(w_cut - w_full, 2))
print('+ CEPS pair-block structure  ', np.round(w_pair - w_full, 2))
print('Frenkel (no CT)              ', np.round(w_fren - w_full, 1))
np.savez(run + '/ceps_blocks.npz', H_pairblock=Hp, keep=np.array(keep))
