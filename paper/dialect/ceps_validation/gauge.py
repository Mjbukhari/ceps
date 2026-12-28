# Align DIALECT state signs with his CEPS gauge. Output: aligned H (meV, DIALECT basis order) + diagnostics.
import sys, numpy as np, pickle, itertools
run, sheet, featp, out = sys.argv[1:5]
BOHR = 0.52917721; HA = 27211.386
mols, pairs = pickle.load(open(sheet, 'rb')); F, G = pickle.load(open(featp, 'rb'))
H = np.load(run + '/exciton_hamiltonian.npy') * HA
lab = [l.split() for l in open(run + '/exciton_basis.txt') if not l.startswith('#')]
mono = {}; cur = None; LEQ = {}; CTC = {}
for line in open(run + '/exciton_gauge.txt'):
    t = line.split()
    if t[0] == 'MONO': cur = dict(idx=int(t[1]), homo=int(t[2]), atoms=[]); mono[cur['idx']] = cur
    elif t[0] == 'ATOM': cur['atoms'].append((int(t[1]), np.array(list(map(float, t[2:5]))) * BOHR, [tuple(map(int, s.split(':'))) for s in t[5:]]))
    elif t[0] == 'HOMO': cur['H'] = np.array(list(map(float, t[1:])))
    elif t[0] == 'LUMO': cur['L'] = np.array(list(map(float, t[1:])))
    elif t[0] == 'LEQ': LEQ[int(t[1])] = (int(t[2]), int(t[3]), np.array(list(map(float, t[4:]))))
    elif t[0] == 'CTC': CTC[int(t[1])] = (int(t[2]), int(t[3]), float(t[4]), float(t[5]))
# match DIALECT monomers -> sheet molecules, and atoms -> his atom order (C then H)
cen = np.array([m['C'].mean(0) for m in mols])
d2s = {}; amap = {}
for di, mo in mono.items():
    xyzC = np.array([a[1] for a in mo['atoms'] if a[0] == 6]); m = int(np.argmin(np.linalg.norm(cen - xyzC.mean(0), axis=1)))
    d2s[di] = m
    hisxyz = np.vstack([mols[m]['C'], mols[m]['H']])
    amap[di] = [int(np.argmin(np.linalg.norm(hisxyz - a[1], axis=1))) for a in mo['atoms']]
    assert sorted(amap[di]) == list(range(len(hisxyz))), 'atom matching failed'
assert sorted(d2s.values()) == list(range(len(mols)))
def pvecs(mo, c, perm):
    nC = len(mols[d2s[mo['idx']]]['C']); P = np.zeros((nC, 3)); k = 0
    for ia, a in enumerate(mo['atoms']):
        for (l, mm) in a[2]:
            if l == 1 and a[0] == 6: P[amap[mo['idx']][ia], perm[mm + 1]] = c[k]
            k += 1
    return P
# find m -> xyz axis mapping: HOMO p-vectors must be parallel to the molecular normal
best = None
for perm in itertools.permutations(range(3)):
    sc = np.mean([np.mean(np.abs(pvecs(mo, mo['H'], perm) @ G[d2s[di]]['nrm']) / (np.linalg.norm(pvecs(mo, mo['H'], perm), axis=1) + 1e-12)) for di, mo in list(mono.items())[:10]])
    if best is None or sc > best[0]: best = (sc, perm)
perm = best[1]; print('p order (m=-1,0,1) -> axes', perm, 'parallel score %.4f' % best[0])
sig = {}; cosO = []
for di, mo in mono.items():
    m = d2s[di]
    for key, his in (('H', 'pnH'), ('L', 'pnL')):
        v = pvecs(mo, mo[key], perm) @ G[m]['nrm']; w = G[m][his]
        c = v @ w / np.linalg.norm(v) / np.linalg.norm(w); cosO.append(abs(c)); sig[(m, key)] = np.sign(c)
print('orbital match |cos|: min %.3f median %.3f' % (min(cosO), np.median(cosO)))
REF1 = {}
S = np.ones(H.shape[0]); cosLE = {0: [], 1: []}; wct = []
for idx, (di, n, q) in LEQ.items():
    m = d2s[di]; qd = np.zeros(len(q)); qd[amap[di]] = q
    if n == 0:
        qh = G[m]['qt']   # his LE0 transition charges (same state character)
    else:
        # DIALECT's LE1 is a different state from his LE1: fix its sign against the first molecule
        # of the same species (rigid copies share atom labels), a consistent gauge across the sheet
        sp = mols[m]['n_rings']
        if sp not in REF1: REF1[sp] = qd.copy()
        qh = REF1[sp]
    c = qd @ qh / np.linalg.norm(qd) / np.linalg.norm(qh); cosLE[n].append(abs(c)); S[idx] = np.sign(c)
for idx, (h, l, c, w) in CTC.items():
    S[idx] = np.sign(c) * sig[(d2s[h], 'H')] * sig[(d2s[l], 'L')]; wct.append(c * c / w)
print('LE0 transition-charge |cos|: min %.3f median %.3f' % (min(cosLE[0]), np.median(cosLE[0])))
print('LE1 transition-charge |cos|: min %.3f median %.3f' % (min(cosLE[1]), np.median(cosLE[1])))
print('CT state weight on HOMO->LUMO: min %.3f median %.3f' % (min(wct), np.median(wct)))
Ha = S[:, None] * H * S[None, :]
# re-index to sheet molecule numbering
ct = {}; le = {}
for l in lab:
    i = int(l[0])
    if l[1] == 'LE': le[(d2s[int(l[2])], int(l[4]))] = i
    else: ct[(d2s[int(l[2])], d2s[int(l[3])])] = i
pickle.dump(dict(H=Ha, le=le, ct=ct, cosLE=cosLE, cosO=cosO, wct=wct), open(out, 'wb'))
# gauge check against his descriptors
agJ = []; agE = []
for p in pairs:
    i, j = p['i'], p['j']; f = F[(i, j)]
    J = Ha[le[(i, 0)], le[(j, 0)]]
    if abs(J) > 5: agJ.append(np.sign(J) == np.sign(f['Jc']))
    for (r, cidx, x) in ((le[(i, 0)], ct[(i, j)], f['eA'][0]), (le[(i, 0)], ct[(j, i)], f['hA'][0]), (le[(j, 0)], ct[(i, j)], f['hB'][0]), (le[(j, 0)], ct[(j, i)], f['eB'][0])):
        v = Ha[r, cidx]
        if abs(v) > 5: agE.append((np.sign(v), np.sign(x), mols[i]['n_rings'], mols[j]['n_rings']))
print('J (>5 meV) sign = sign(Jc):', int(np.sum(agJ)), '/', len(agJ))
a = np.array(agE); print('LE0-CT (>5 meV) sign = sign(overlap):', int(np.sum(a[:, 0] == a[:, 1])), '/', len(a))
