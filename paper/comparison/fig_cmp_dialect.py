# DIALECT blend: reference spectrum (all 341 DIALECT pair blocks) against CEPS, and certified windows.
import sys; sys.path.insert(0, '/mnt/project-files/excitons-rewrite/figures_ncs/code')
from nst import *
from matplotlib.patches import Rectangle
nst_out = '/mnt/project-files/excitons-rewrite/figures_ncs/comparison'
d = np.load(sys.argv[1] if len(sys.argv) > 1 else 'dialect_compare.npz')
E = np.linspace(1.95, 2.75, 1600); sig = 0.025
def spec(w, f):
    w = w / 1000.0; return (f[None] * np.exp(-0.5 * ((E[:, None] - w[None]) / sig) ** 2)).sum(1)
ref = spec(d['wt'], d['ft']); s0 = spec(d['w0'], d['f0']); s40 = spec(d['w40'], d['f40']); nrm = ref.max()
fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.25), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.30))
a.fill_between(E, 0, ref / nrm, color=LG, lw=0, label='DIALECT, all 341 pair blocks')
a.plot(E, ref / nrm, color=GREY, lw=0.6)
a.plot(E, s0 / nrm, color=CRIM, lw=0.9, label='CEPS, 24 training pairs')
a.plot(E, s40 / nrm, color=BLUE, lw=0.9, label='CEPS, + 40 certified pairs')
a.set_xlim(E[0], E[-1]); a.set_ylim(0, 1.5); a.set_yticks([0, 0.5, 1.0])
a.set_xlabel('energy (eV)'); a.set_ylabel('absorption (normalized)')
a.legend(loc='upper left', bbox_to_anchor=(0.27, 1.02))
lab(a, 'a', -0.12)
steps = [0, 5, 40, 80]; cols = [CRIM, SAFF, TEAL, BLUE]
for i, n in enumerate(steps):
    w = d[f'w{n}'][:3]; bb = d[f'b{n}']
    for k in range(3):
        x0 = i + (k - 1) * 0.24
        b.add_patch(Rectangle((x0 - 0.09, w[k] - bb[k]), 0.18, 2 * bb[k], color=cols[i], alpha=0.30, lw=0))
        b.plot([x0 - 0.09, x0 + 0.09], [w[k]] * 2, color=cols[i], lw=0.9, solid_capstyle='butt')
        b.plot([x0 - 0.11, x0 + 0.11], [d['wt'][k]] * 2, color=DARK, lw=0.5, solid_capstyle='butt')
b.set_xticks(range(4)); b.set_xticklabels([r'0', r'5', r'40', r'80'])
b.set_xlim(-0.55, 3.55); b.set_ylim(1945, 2135)
b.set_xlabel('certified pairs added'); b.set_ylabel(r'$E_1$, $E_2$, $E_3$ (meV)')
from matplotlib.lines import Line2D
b.legend(handles=[Rectangle((0, 0), 1, 1, color=GREY, alpha=0.35, lw=0), Line2D([], [], color=GREY, lw=0.9), Line2D([], [], color=DARK, lw=0.5)],
         labels=['certified window', 'CEPS energy', 'DIALECT energy'], loc='upper right', ncol=1)
lab(b, 'b', -0.2)
import nst; nst.OUT = nst_out; nst.save(fig, 'cmp_dialect')
for n in steps: print(n, np.round(np.abs(d[f'w{n}'][:3] - d['wt'][:3]), 2), np.round(d[f'b{n}'], 1))
cc = lambda x, y: np.corrcoef(x, y)[0, 1]; print('spectrum r n0', cc(ref, s0), 'n40', cc(ref, s40))
