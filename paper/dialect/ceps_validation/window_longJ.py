import sys, numpy as np, pickle, json, scipy.linalg as sla
Hf, ctif, out = sys.argv[1:4]
H = np.load(Hf); cti = pickle.load(open(ctif, 'rb')); nLE = 200; lam = np.linalg.eigvalsh(H); kk = [0, 1, 2]
pblk = [list(v) for v in cti.values()]
def bounds(Kidx, Qb, mode):
    Q = [i for b in Qb for i in b]; HKK = H[np.ix_(Kidx, Kidx)]; W = H[np.ix_(Kidx, Q)]; HQ = H[np.ix_(Q, Q)]
    if mode == 'scalar':
        c = np.linalg.eigvalsh(HQ)[0]; Wr = W; d = np.full(len(Q), c)
    else:
        pos = np.cumsum([0] + [len(b) for b in Qb]); Wr = np.zeros_like(W); d = np.zeros(len(Q))
        for i in range(len(Qb)):
            w, v = np.linalg.eigh(HQ[pos[i]:pos[i+1], pos[i]:pos[i+1]]); Wr[:, pos[i]:pos[i+1]] = W[:, pos[i]:pos[i+1]] @ v; d[pos[i]:pos[i+1]] = w
        E = HQ.copy()
        for i in range(len(Qb)): E[pos[i]:pos[i+1], pos[i]:pos[i+1]] = 0
        assert not np.any(E)
    th, U = np.linalg.eigh(HKK); lo_b = []
    for k in kk:
        f = lambda l: sla.eigh(HKK - (Wr / (d - l)) @ Wr.T, eigvals_only=True, subset_by_index=[k, k])[0] - l
        lo = th[k] - 3000; hi = min(th[k], d.min() - 1e-6)
        if f(hi) >= 0: lo_b.append(hi); continue
        for _ in range(40):
            m = .5 * (lo + hi)
            if f(m) > 0: lo = m
            else: hi = m
        lo_b.append(lo)
    return th, U, np.array(lo_b)
LE = list(range(nLE)); keep = []; rest = list(range(len(pblk))); log = []
while rest:
    K = LE + [i for b in keep for i in pblk[b]]; Qb = [pblk[b] for b in rest]
    th, U, lb = bounds(K, Qb, 'block'); _, _, ls = bounds(K, Qb, 'scalar')
    up = th[kk]; e = dict(nCT=len(K) - nLE, err=float((up - lam[kk]).max()), w_block=float((up - lb).max()), w_scalar=float((up - ls).max()),
        ok=bool(np.all((lb <= lam[kk] + 1e-6) & (lam[kk] <= up + 1e-6))))
    log.append(e); print(e, flush=True)
    if e['w_block'] <= 0.5: break
    Q = [i for b in Qb for i in b]; Wm = H[np.ix_(K, Q)]; diag = np.diag(H)[Q]; qpos = np.cumsum([0] + [len(b) for b in Qb]); s = np.zeros(len(Q))
    for k in kk: s += (Wm.T @ U[:, k]) ** 2 / (diag - th[k])
    sb = [s[qpos[i]:qpos[i+1]].sum() for i in range(len(rest))]
    for i in sorted(np.argsort(sb)[::-1][:5], reverse=True): keep.append(rest.pop(i))
json.dump(dict(lam=lam[:3].tolist(), log=log), open(out, 'w'), indent=1)
