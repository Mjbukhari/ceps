# Learning curves on the pentacene film: CEPS coupling model against the rival ML models, same random training pairs,
# same held-out test pairs. Magnitudes |J| are compared because a geometry-only model cannot know the arbitrary
# sign convention of each molecule's transition density.
import sys, json, time, numpy as np, torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, KFold
d = np.load(sys.argv[1]); f = np.load(sys.argv[2]); out = sys.argv[3]
sizes = [int(s) for s in sys.argv[4].split(',')]; methods = sys.argv[5].split(',')
Jg, JT, dJ, isC = d['Jg'], d['JT'], d['dJ'], d['isC']; y = np.abs(Jg); n = len(y)
aev = torch.tensor(f['aev']); bag = f['bag']; Ct = torch.tensor(isC)
rng = np.random.default_rng(1); perm = rng.permutation(n); TEST = perm[:1427]; POOL = perm[1427:]
torch.set_num_threads(4)
def stats(p, idx): e = np.abs(p[idx] - y[idx]); return dict(mae=float(e.mean()), r2=float(1 - ((p[idx] - y[idx]) ** 2).sum() / ((y[idx] - y[idx].mean()) ** 2).sum()))
def ceps(tr):
    X = np.c_[JT, dJ]; c = np.linalg.lstsq(X[tr], Jg[tr], rcond=None)[0]; return np.abs(X @ c)
def tresp(tr):
    c = np.sum(JT[tr] * Jg[tr]) / np.sum(JT[tr] ** 2); return np.abs(c * JT)
def krr(tr):
    X = np.log(bag + 1e-6); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = (X - mu) / sd
    ym = y[tr].mean(); g = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]; a = [1e-6, 1e-4, 1e-2, 1e-1]
    if len(tr) >= 10:
        cv = GridSearchCV(KernelRidge(kernel='laplacian'), dict(gamma=g, alpha=a), cv=KFold(min(5, len(tr) // 2), shuffle=True, random_state=0), scoring='neg_mean_absolute_error')
        m = cv.fit(Z[tr], y[tr] - ym).best_estimator_
    else: m = KernelRidge(kernel='laplacian', gamma=1e-3, alpha=1e-4).fit(Z[tr], y[tr] - ym)
    return m.predict(Z) + ym
class ANI(torch.nn.Module):
    def __init__(s):
        super().__init__()
        mk = lambda: torch.nn.Sequential(torch.nn.Linear(128, 96), torch.nn.CELU(0.1), torch.nn.Linear(96, 64), torch.nn.CELU(0.1), torch.nn.Linear(64, 1))
        s.C, s.H = mk(), mk()
    def forward(s, G, c): return torch.where(c, s.C(G).squeeze(-1), s.H(G).squeeze(-1)).sum(-1)
def ani(tr, seed):
    torch.manual_seed(seed); mu = aev[tr].reshape(-1, 128).mean(0); sd = aev[tr].reshape(-1, 128).std(0) + 1e-4
    G = (aev - mu) / sd; ym, ys = y[tr].mean(), y[tr].std() + 1e-6; Y = torch.tensor((y - ym) / ys, dtype=torch.float32)
    tr = np.array(tr); r = np.random.default_rng(seed).permutation(len(tr))
    nv = max(2, len(tr) // 10) if len(tr) >= 40 else 0; va, tt = tr[r[:nv]], tr[r[nv:]]
    net = ANI(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = 4000; bs = min(256, len(tt)); best = (np.inf, None); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        b = tt[np.random.default_rng(it + 1000 * seed).choice(len(tt), bs, replace=False)] if len(tt) > bs else tt
        loss = ((net(G[b], Ct[b]) - Y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if nv and it % 100 == 99:
            with torch.no_grad(): v = float(((net(G[va], Ct[va]) - Y[va]) ** 2).mean())
            if v < best[0]: best = (v, {k: t.clone() for k, t in net.state_dict().items()})
    if best[1] is not None: net.load_state_dict(best[1])
    with torch.no_grad(): p = torch.cat([net(G[i:i + 500], Ct[i:i + 500]) for i in range(0, n, 500)]).numpy()
    return p * ys + ym
res = json.load(open(out)) if len(sys.argv) > 6 else {}
for m in methods:
    for s in sizes:
        for seed in range(3 if s <= 400 else 1):
            tr = list(np.random.default_rng(100 + seed).choice(POOL, s, replace=False)); t0 = time.time()
            p = {'ceps': lambda: ceps(tr), 'tresp': lambda: tresp(tr), 'krr': lambda: krr(tr), 'ani': lambda: ani(tr, seed)}[m]()
            st = stats(p, TEST); res.setdefault(m, {}).setdefault(str(s), []).append(st)
            print(m, s, seed, 'MAE %.2f meV  R2 %.4f  (%.0fs)' % (st['mae'], st['r2'], time.time() - t0), flush=True)
            if m in ('ani', 'krr') and s in (27, 3500): np.save(out.replace('.json', f'_{m}_{s}_{seed}.npy'), p)
        json.dump(res, open(out, 'w'), indent=1)
np.save(out.replace('.json', '_test.npy'), TEST)
