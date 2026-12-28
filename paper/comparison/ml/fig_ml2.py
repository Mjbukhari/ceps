# CEPS against published ML Hamiltonian models on the amorphous pentacene film, judged against the exact TDDFT values.
import sys, json; sys.path.insert(0, '/mnt/project-files/excitons-rewrite/figures_ncs/code')
from nst import *
import nst
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
nst.OUT = '/mnt/project-files/excitons-rewrite/figures_ncs'
INK = '#222222'; NET = '#8E6C8A'; KER = '#6F8F72'; CEP = '#2F5D8A'; WIN = '#C9D6E3'
S = json.load(open('ml_states.json')); d = np.load(sys.argv[1]); Jg = d['Jg']; T = np.load('ml_bench_test.npy')
Jp = np.load(sys.argv[2])['Jp']; sg = np.sign(Jg)
P = [('network, Ren et al.', '3\\,500 TDDFT pairs', sg * np.abs(np.load('ml_bench_ani_3500_0.npy')), NET),
     ('kernel model, Farahvash et al.', '3\\,500 TDDFT pairs', sg * np.abs(np.load('ml_bench_krr_3500_0.npy')), KER),
     ('CEPS', '12 TDDFT pairs', Jp, CEP)]
fig = plt.figure(figsize=(W2, 2.55))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.45], wspace=0.16, left=0.06, right=0.99, bottom=0.25, top=0.88)
L = 120
for i, (name, cost, p, col) in enumerate(P):
    ax = fig.add_subplot(gs[i])
    ax.plot([-L, L], [-L, L], color=INK, lw=0.6, zorder=1)
    ax.scatter(Jg[T], p[T], s=1.8, color=col, lw=0, alpha=0.75, rasterized=True, zorder=2)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect('equal'); ax.set_xticks([-100, 0, 100]); ax.set_yticks([-100, 0, 100])
    ax.set_xlabel(r'TDDFT $J$ (meV)')
    if i == 0: ax.set_ylabel(r'predicted $J$ (meV)')
    else: ax.set_yticklabels([])
    mae = np.abs(p[T] - Jg[T]).mean()
    ax.set_title(name + '\n' + cost, fontsize=6.0, pad=3, color=INK); print(name, round(mae, 3))
b = fig.add_subplot(gs[3]); pos = b.get_position(); b.set_position([pos.x0 + 0.06, pos.y0, pos.width - 0.06, pos.height])
cols = [('ani_27', '27', NET), ('ani_3500', '3\\,500', NET), ('krr_27', '27', KER), ('krr_3500', '3\\,500', KER), ('ceps_15', '27', CEP)]
E0 = np.array(S['E_tddft'])
for k in range(3):
    b.add_patch(Rectangle((3.62, S['E_ceps_15'][k] - S['cepsb_15'][k]), 0.76, 2 * S['cepsb_15'][k], color=WIN, lw=0, zorder=0))
    b.plot([-0.5, 4.5], [E0[k]] * 2, color=INK, lw=0.6, zorder=1)
for x, (key, cost, col) in enumerate(cols):
    for e in S['E_' + key]: b.plot([x - 0.3, x + 0.3], [e, e], color=col, lw=1.6, solid_capstyle='butt', zorder=3)
b.set_xlim(-0.5, 4.5); b.set_ylim(1900, 1943)
b.set_xticks(range(5)); b.set_xticklabels([c[1] for c in cols])
b.set_xlabel('TDDFT pairs used'); b.set_ylabel(r'$E_1$, $E_2$, $E_3$ of the film (meV)')
fig.legend(handles=[Line2D([], [], color=INK, lw=0.6), Rectangle((0, 0), 1, 1, color=WIN, lw=0), Line2D([], [], color=NET, lw=1.6), Line2D([], [], color=KER, lw=1.6), Line2D([], [], color=CEP, lw=1.6)],
         labels=['TDDFT, all 4\\,927 pairs', 'CEPS certified window', 'network', 'kernel model', 'CEPS'], loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=5, columnspacing=1.8, handlelength=1.4)
fig.text(0.01, 0.97, r'\textbf{a}', fontsize=8, va='top'); fig.text(b.get_position().x0 - 0.06, 0.97, r'\textbf{b}', fontsize=8, va='top')
nst.save(fig, 'fig_ml_comparison')
