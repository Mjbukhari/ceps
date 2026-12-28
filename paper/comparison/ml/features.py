# Descriptors for the rival models: ANI-type atomic environment vectors (Ren, Chen and Liu use a modified TorchANI)
# and a bag of intermolecular Coulomb terms for kernel ridge regression (Coulomb-matrix route of Farahvash et al.).
import sys, numpy as np
d = np.load(sys.argv[1]); X, isC = d['X'], d['isC']; out = sys.argv[2]
N, A, _ = X.shape
# ANI-1x radial and angular parameters
Rcr, Rca = 5.2, 3.5
EtaR, ShfR = 16.0, np.linspace(0.9, 5.2, 17)[:-1]
EtaA, Zeta, ShfA, ShfZ = 8.0, 32.0, np.linspace(0.9, 3.5, 5)[:-1], (np.arange(8) + 0.5) * np.pi / 8
fc = lambda r, rc: np.where(r < rc, 0.5 * np.cos(np.pi * r / rc) + 0.5, 0.0)
aev = np.zeros((N, A, 2 * 16 + 3 * 32), np.float32)
for n in range(N):
    x = X[n]; c = isC[n]; D = np.linalg.norm(x[:, None] - x[None], axis=-1); np.fill_diagonal(D, 1e9)
    rad = 0.25 * np.exp(-EtaR * (D[..., None] - ShfR) ** 2) * fc(D, Rcr)[..., None]      # (A,A,16)
    aev[n, :, :16] = rad[:, c].sum(1); aev[n, :, 16:32] = rad[:, ~c].sum(1)
    for i in range(A):
        nb = np.where(D[i] < Rca)[0]
        if len(nb) < 2: continue
        v = x[nb] - x[i]; r = D[i, nb]; j, k = np.triu_indices(len(nb), 1)
        cos = np.clip((v[j] * v[k]).sum(1) / (r[j] * r[k]), -1, 1); th = np.arccos(0.95 * cos)
        f1 = (2 ** (1 - Zeta)) * (1 + np.cos(th[:, None] - ShfZ)) ** Zeta                         # (p,8)
        f2 = np.exp(-EtaA * (((r[j] + r[k]) / 2)[:, None] - ShfA) ** 2) * (fc(r[j], Rca) * fc(r[k], Rca))[:, None]  # (p,4)
        t = 2 * (f1[:, :, None] * f2[:, None, :]).reshape(len(j), 32)
        cj, ck = c[nb][j], c[nb][k]; typ = np.where(cj & ck, 0, np.where(~cj & ~ck, 2, 1))
        for q in range(3): aev[n, i, 32 + 32 * q: 64 + 32 * q] = t[typ == q].sum(0)
# bag of intermolecular Coulomb terms Z_i Z_j / r_ij, sorted within each element pair, largest first
Zs = lambda c: np.where(c, 6.0, 1.0); K = {('C', 'C'): 120, ('C', 'H'): 160, ('H', 'H'): 80}
bag = np.zeros((N, sum(K.values())), np.float32)
for n in range(N):
    a, b = X[n, :36], X[n, 36:]; ca, cb = isC[n, :36], isC[n, 36:]
    M = Zs(ca)[:, None] * Zs(cb)[None] / np.linalg.norm(a[:, None] - b[None], axis=-1)
    o = 0
    for (p, q), k in K.items():
        m = ((ca[:, None] if p == 'C' else ~ca[:, None]) & (cb[None] if q == 'C' else ~cb[None]))
        if p != q: m = m | ((~ca[:, None]) & cb[None])
        v = np.sort(M[m])[::-1][:k]; bag[n, o:o + len(v)] = v; o += k
np.savez(out, aev=aev, bag=bag)
print(aev.shape, bag.shape, float(aev.mean()), float(bag.mean()))
