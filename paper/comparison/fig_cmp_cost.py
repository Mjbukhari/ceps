# Cost against accuracy: CEPS against distance and random selection, and the pair calculations of each study.
import sys, json; sys.path.insert(0, '/mnt/project-files/excitons-rewrite/figures_ncs/code')
from nst import *
import nst
nst.OUT = '/mnt/project-files/excitons-rewrite/figures_ncs/comparison'
pent = json.load(open(sys.argv[1])); dial = json.load(open(sys.argv[2]))
fig, (a, b, c) = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.25], wspace=0.56))
def curve(ax, steps, ntr, key, col, lab_):
    e = np.array([max(s) for s in steps]); n = ntr + np.arange(len(e)); ax.plot(n, e, color=col, lw=1.0, label=lab_)
mx = lambda L: [s[0] for s in L]
curve(a, mx(pent['cert']), 12, 0, BLUE, 'CEPS')
curve(a, mx(pent['com']), 12, 0, TEAL, 'nearest centres')
curve(a, mx(pent['atom']), 12, 0, SAFF, 'nearest atoms')
curve(a, list(np.mean([[max(s[0]) for s in rr] for rr in pent['random']], 0)[:, None]), 12, 0, GREY, 'random')
a.axvline(4927, color=DARK, lw=0.6); a.text(4927 * 0.85, 4.2, 'all 4\\,927', ha='right', va='top', fontsize=5.6)
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(10, 7000); a.set_ylim(0.01, 5)
a.set_xlabel('TDDFT pair calculations, pentacene film'); a.set_ylabel(r'worst error, $E_1$--$E_3$ (meV)')
a.legend(loc='lower left', bbox_to_anchor=(0.43, 0.03)); lab(a, 'a', -0.3)
dm = lambda L: [s['err'] for s in L]
curve(b, dm(dial['cert']), 24, 0, BLUE, 'CEPS')
curve(b, dm(dial['nearest_atom']), 24, 0, SAFF, 'nearest atoms')
curve(b, list(np.mean([[max(s['err']) for s in rr] for rr in dial['random']], 0)[:, None]), 24, 0, GREY, 'random')
b.axvline(341, color=DARK, lw=0.6); b.text(341 * 0.93, 50, 'all 341', ha='right', va='top', fontsize=5.6)
b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(20, 420); b.set_ylim(0.03, 60)
import matplotlib.ticker as mt
b.xaxis.set_minor_formatter(mt.NullFormatter()); b.set_xticks([20, 50, 100, 200, 400]); b.set_xticklabels(['20', '50', '100', '200', '400'])
b.set_xlabel('TDDFT-B pair calculations, DIALECT blend'); b.set_ylabel(r'worst error, $E_1$--$E_3$ (meV)')
lab(b, 'b', -0.3)
rows = [('Y6 film', 16455, 48, 'this work'), ('pentacene film', 4927, 15, 'Packwood'),
        ('DIALECT blend', 341, 80, 'DIALECT'), ('PM6:Y6 complexes', 4500, None, 'Pratik'), ('Y6 crystal', 334, None, 'Liu, Andrienko')]
y = np.arange(len(rows))[::-1]; h = 0.36
for yy, (name, full, ceps, src) in zip(y, rows):
    c.barh(yy + h / 2, full, h, color=LG, lw=0); c.text(full * 1.12, yy + h / 2, f'{full:,}'.replace(',', '\\,'), va='center', fontsize=5.6)
    if ceps: c.barh(yy - h / 2, ceps, h, color=BLUE, lw=0); c.text(ceps * 1.12, yy - h / 2, str(ceps), va='center', fontsize=5.6, color=BLUE)
c.set_yticks(y); c.set_yticklabels([f'{r[0]}\n({r[3]})' for r in rows], fontsize=5.6)
c.set_xscale('log'); c.set_xlim(5, 2e5); c.set_xlabel('pair calculations')
from matplotlib.patches import Rectangle
c.legend(handles=[Rectangle((0, 0), 1, 1, color=LG, lw=0), Rectangle((0, 0), 1, 1, color=BLUE, lw=0)], labels=['full calculation', 'CEPS'], loc='lower right')
lab(c, 'c', -0.5)
nst.save(fig, 'cmp_cost')
