# One comparison figure: CEPS against published ML Hamiltonian models on the amorphous pentacene film.
import sys, json; sys.path.insert(0, '/mnt/project-files/excitons-rewrite/figures_ncs/code')
from nst import *
import nst
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.ticker as mt
nst.OUT = '/mnt/project-files/excitons-rewrite/figures_ncs'
B = json.load(open('ml_bench.json')); S = json.load(open('ml_states.json'))
setd = np.load(sys.argv[1]); y = np.abs(setd['Jg']); TEST = np.load('ml_bench_test.npy')
Jp = np.abs(np.load(sys.argv[2])['Jp']); pk = np.load('ml_bench_krr_3500_0.npy')
fig = plt.figure(figsize=(W2, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 0.85], wspace=0.72, left=0.07, right=0.99, bottom=0.27, top=0.95)
a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
M = [('ani', 'network, Ren et al.', CRIM), ('krr', 'kernel model, Farahvash et al.', SAFF), ('tresp', 'transition charges, Cignoni et al.', TEAL), ('ceps', 'CEPS', BLUE)]
for key, name, col in M:
    ns = sorted(int(s) for s in B[key]); u = np.array([[1 - r['r2'] for r in B[key][str(s)]] for s in ns], dtype=object)
    mean = np.array([np.mean(v) for v in u]); lo = np.array([np.min(v) for v in u]); hi = np.array([np.max(v) for v in u])
    a.fill_between(ns, lo, hi, color=col, alpha=0.18, lw=0); a.plot(ns, mean, color=col, lw=1.1, label=name)
a.scatter([2400], [0.23], s=16, color=DARK, marker='D', lw=0, zorder=5, label='Wechwithayakhlung et al., published')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(10, 4000); a.set_ylim(1e-3, 1.2)
a.set_xlabel('TDDFT pairs used for training'); a.set_ylabel(r'unexplained variance, $1-R^2$')
lab(a, 'a', -0.3)
rows = [('ani_27', 'network, 27 pairs', CRIM), ('ani_3500', 'network, 3\\,500 pairs', CRIM), ('krr_27', 'kernel, 27 pairs', SAFF),
        ('krr_3500', 'kernel, 3\\,500 pairs', SAFF), ('ceps_15', 'CEPS, 27 pairs', BLUE)]
yy = np.arange(len(rows))[::-1]
for yv, (k, name, col) in zip(yy, rows):
    e = max(S[k]); light = '27' in k and 'ceps' not in k
    if k.startswith('ceps'):
        bb = max(S['cepsb_15']); b.barh(yv, bb, 0.62, color=SKY, alpha=0.45, lw=0)
    b.barh(yv, e, 0.62 if not k.startswith('ceps') else 0.3, color=col, alpha=0.55 if light else 1.0, lw=0)
    b.text(e * 1.15 if not k.startswith('ceps') else max(S['cepsb_15']) * 1.15, yv, ('%.2f' % e if e < 1 else '%.1f' % e) + ' meV', va='center', fontsize=5.6)
b.set_yticks(yy); b.set_yticklabels([r[1] for r in rows], fontsize=5.8)
b.set_xscale('log'); b.set_xlim(0.05, 200); b.set_xlabel(r'worst error of $E_1$--$E_3$ (meV)')
lab(b, 'b', -0.62)
mae = lambda p: np.abs(p[TEST] - y[TEST]).mean()
c.scatter(y[TEST], pk[TEST], s=1.6, color=SAFF, lw=0, alpha=0.6, rasterized=True)
c.scatter(y[TEST], Jp[TEST], s=1.6, color=BLUE, lw=0, alpha=0.8, rasterized=True)
c.plot([0, 120], [0, 120], color=DARK, lw=0.5)
c.set_xlim(0, 120); c.set_ylim(0, 120); c.set_xticks([0, 40, 80, 120]); c.set_yticks([0, 40, 80, 120])
c.set_xlabel(r'TDDFT $|J|$ (meV)'); c.set_ylabel(r'predicted $|J|$ (meV)')
mae = lambda p: np.abs(p[TEST] - y[TEST]).mean()
lab(c, 'c', -0.3)
h, l = a.get_legend_handles_labels()
h.append(Rectangle((0, 0), 1, 1, color=SKY, alpha=0.6, lw=0)); l.append('CEPS certified bound')
fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.52, 0.0), ncol=3, fontsize=5.8, columnspacing=1.6, handlelength=1.5)
nst.save(fig, 'fig_ml_comparison')
print('mae kernel', mae(pk), 'ceps', mae(Jp))
