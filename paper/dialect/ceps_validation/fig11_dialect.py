import sys, json, pickle; sys.path.insert(0, '/home/user/figs')
from style import *
import matplotlib.pyplot as plt, numpy as np
r = json.load(open('/home/user/runs/ceps_dialect.json'))
D = pickle.load(open('/home/user/runs/dialect_aligned.pkl', 'rb')); F, G = pickle.load(open('/home/user/runs/his_feats.pkl', 'rb'))
mols, pairs = pickle.load(open('/home/user/runs/blend100/sheet.pkl', 'rb')); P = {(p['i'], p['j']) for p in pairs}
Ha, le = D['H'], D['le']; BOHR = 0.52917721
J = []; Jc = []; inl = []
for i in range(100):
    for j in range(i + 1, 100):
        a, b = G[i], G[j]; rr = np.linalg.norm(a['xyz'][:, None] - b['xyz'][None], axis=-1) / BOHR
        Jc.append(a['qt'] @ (1 / rr) @ b['qt'] * 27211.386); J.append(Ha[le[(i, 0)], le[(j, 0)]]); inl.append((i, j) in P)
J = np.array(J); Jc = np.array(Jc); inl = np.array(inl); far = ~inl
s = np.linalg.lstsq(Jc[far & (np.abs(J) > 1), None], J[far & (np.abs(J) > 1)], rcond=None)[0][0]
fig, axs = plt.subplots(1, 3, figsize=(SC1, 2.35), gridspec_kw=dict(wspace=0.42))
ax = axs[0]; n = np.arange(len(r['cert']))
E = np.array([max(x['err']) for x in r['cert']]); B = np.array([max(x['bwc']) for x in r['cert']])
EN = np.array([max(x['err']) for x in r['nearest_atom']]); ER = np.mean([[max(x['err']) for x in rr] for rr in r['random']], 0)
ax.plot(n, B, color=CERT, ls=(0, (3, 1.5)), lw=1.2, label='certified bound')
ax.plot(n, E, color=CERT, lw=1.6, label='true error, certificate')
ax.plot(n, EN, color=NEAR, ls=(0, (4, 1.5)), lw=1.1, label='true error, nearest atom')
ax.plot(n, ER, color='#999', lw=1.0, label='true error, random')
ax.set_yscale('log'); ax.set_ylim(0.03, 120); ax.set_xlim(0, 80); ax.set_xticks([0, 20, 40, 60, 80])
ax.set_xlabel('pairs recomputed, $n$'); ax.set_ylabel(r'worst of $E_1$--$E_3$ (meV)')
ax.legend(loc='lower left', fontsize=5.6, handlelength=2.0)
ax.text(-0.27, 1.03, r'\textbf{(a)}', transform=ax.transAxes, fontsize=9)
ax = axs[1]
allr = r['cert'] + r['nearest_atom'] + [x for rr in r['random'] for x in rr]
te = np.array([e for x in allr for e in x['err']]); tb = np.array([b for x in allr for b in x['bwc']])
ax.scatter(te, tb, s=3, color=CERT, alpha=0.35, lw=0)
ax.plot([1e-3, 300], [1e-3, 300], color='#333', lw=0.7); ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(5e-3, 100); ax.set_ylim(5e-2, 300)
ax.text(0.05, 0.94, r'%d of %d checks:' % ((tb >= te).sum(), len(te)) + '\n' + r'bound $\ge$ true error', transform=ax.transAxes, ha='left', va='top', fontsize=6.2)
ax.set_xlabel(r'true error $|\Delta_k|$ (meV)'); ax.set_ylabel(r'certified bound $b_k$ (meV)')
ax.text(-0.27, 1.03, r'\textbf{(b)}', transform=ax.transAxes, fontsize=9)
ax = axs[2]
ax.scatter(s * Jc[inl], J[inl], s=5, color=TET, alpha=0.8, lw=0, label='in the pair list')
ax.scatter(s * Jc[far], J[far], s=3, color=PEN, alpha=0.6, lw=0, label='outside the pair list')
lim = 50; ax.plot([-lim, lim], [-lim, lim], color='#333', lw=0.7)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel(r'%.2f\,$J^{c}$ (meV)' % s); ax.set_ylabel(r'DIALECT $J$ (meV)')
ax.legend(loc='upper left', fontsize=5.6, handletextpad=0.2, markerscale=2)
ax.text(-0.27, 1.03, r'\textbf{(c)}', transform=ax.transAxes, fontsize=9)
save(fig, 'fig11_dialect')
print('scale', s, 'covered', (tb >= te).sum(), len(te))
