# Amorphous pentacene film: TDDFT reference (all 4,927 pair couplings) against CEPS.
import sys; sys.path.insert(0, '/mnt/project-files/excitons-rewrite/figures_ncs/code')
from nst import *
import nst
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
nst.OUT = '/mnt/project-files/excitons-rewrite/figures_ncs/comparison'
d = np.load(sys.argv[1] if len(sys.argv) > 1 else 'pent_compare.npz')
J, Jh, wt, w0 = d['J'], d['Jh'], d['wt'], d['w0']
fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.2), gridspec_kw=dict(width_ratios=[1, 1, 0.95], wspace=0.42))
bins = np.arange(-120, 122, 4)
a.hist(J, bins=bins, color=LG, lw=0, label='TDDFT, 4\\,927 pairs')
a.hist(Jh, bins=bins, histtype='step', color=BLUE, lw=0.8, label='CEPS, 12 training pairs')
a.set_yscale('log'); a.set_xlim(-120, 120); a.set_ylim(0.7, 2e4)
a.set_xlabel('excitonic coupling $J$ (meV)'); a.set_ylabel('number of pairs')
a.legend(loc='upper left')
lab(a, 'a', -0.25)
E = np.linspace(wt.min() - 40, wt.max() + 40, 2000); sig = 8.0
dos = lambda w: np.exp(-0.5 * ((E[:, None] - w[None]) / sig) ** 2).sum(1) / (sig * np.sqrt(2 * np.pi))
r, m = dos(wt), dos(w0)
b.fill_between(E / 1000, 0, r, color=LG, lw=0, label='TDDFT Hamiltonian')
b.plot(E / 1000, m, color=BLUE, lw=0.8, label='CEPS, 12 training pairs')
b.set_xlim(E[0] / 1000, E[-1] / 1000); b.set_ylim(0, r.max() * 1.35)
b.set_xlabel('exciton energy (eV)'); b.set_ylabel(r'density of states (meV$^{-1}$)')
b.legend(loc='upper left')
lab(b, 'b', -0.25)
steps = [0, 3, 15, 40]; cols = [CRIM, SAFF, TEAL, BLUE]
for i, n in enumerate(steps):
    w = d[f'w{n}'][:3]; bb = d[f'b{n}']
    for k in range(3):
        x0 = i + (k - 1) * 0.24
        c.add_patch(Rectangle((x0 - 0.09, w[k] - bb[k]), 0.18, 2 * bb[k], color=cols[i], alpha=0.30, lw=0))
        c.plot([x0 - 0.09, x0 + 0.09], [w[k]] * 2, color=cols[i], lw=0.9, solid_capstyle='butt')
        c.plot([x0 - 0.11, x0 + 0.11], [wt[k]] * 2, color=DARK, lw=0.5, solid_capstyle='butt')
c.set_xticks(range(4)); c.set_xticklabels([str(s) for s in steps]); c.set_xlim(-0.55, 3.55)
lo = min(d[f'w{n}'][0] - d[f'b{n}'][0] for n in steps); hi = max(d[f'w{n}'][2] + d[f'b{n}'][2] for n in steps)
c.set_ylim(lo - 4, hi + 0.55 * (hi - lo))
c.set_xlabel('certified pairs added'); c.set_ylabel(r'$E_1$, $E_2$, $E_3$ (meV)')
c.legend(handles=[Rectangle((0, 0), 1, 1, color=GREY, alpha=0.35, lw=0), Line2D([], [], color=GREY, lw=0.9), Line2D([], [], color=DARK, lw=0.5)],
         labels=['certified window', 'CEPS energy', 'TDDFT energy'], loc='upper right')
lab(c, 'c', -0.3)
nst.save(fig, 'cmp_pentacene')
print('DOS r', np.corrcoef(r, m)[0, 1], 'mean |dE| all states', np.abs(w0 - wt).mean())
