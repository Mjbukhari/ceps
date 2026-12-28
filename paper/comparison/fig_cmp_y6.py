# Y6 film: twisted end groups and the low-lying dark state, against Pratik et al. (EES 2025, wB97X-D, 4,500 complexes).
import sys; sys.path.insert(0, '/mnt/project-files/excitons-rewrite/figures_ncs/code')
from nst import *
import nst
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
nst.OUT = '/mnt/project-files/excitons-rewrite/figures_ncs/comparison'
z = np.load(sys.argv[1] if len(sys.argv) > 1 else '../twist_mono.npz')
E, tt, f, ta = z['E'] / 1000, z['tt'], z['f'], z['tall']
fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.30))
bins = np.arange(0, 92, 3)
a.hist(ta, bins=bins, color=LG, lw=0, label='this work, 4\\,000-molecule film')
a.hist(ta[ta > 60], bins=bins, color=CRIM, lw=0, label=r'twist $>60^\circ$: %.2f\%% of molecules' % (100 * (ta > 60).mean()))
a.set_yscale('log'); a.set_xlim(0, 90); a.set_ylim(0.7, 3e3); a.set_xticks([0, 30, 60, 90])
a.set_xlabel(r'end-group twist angle (deg)'); a.set_ylabel('number of molecules')
h, l = a.get_legend_handles_labels()
h.append(Rectangle((0, 0), 1, 1, color='none')); l.append(r'Pratik et al.: 0.4\% of complexes')
a.legend(h, l, loc='upper right')
lab(a, 'a', -0.16)
b.axhspan(1.495 - 0.040, 1.495 + 0.040, color=SKY, alpha=0.35, lw=0, zorder=0)
b.axhline(1.84, xmin=0, xmax=1, color=TEAL, lw=0.8, zorder=1)
bright = f > 0.5
b.scatter(tt[bright], E[bright], s=7, color=BLUE, lw=0, zorder=3)
b.scatter(tt[~bright], E[~bright], s=7, facecolor='white', edgecolor=BLUE, lw=0.5, zorder=3)
b.scatter([85], [1.17], s=22, color=CRIM, lw=0, marker='D', zorder=4)
b.set_xlim(0, 92); b.set_ylim(1.05, 2.45); b.set_xticks([0, 30, 60, 90])
b.set_xlabel(r'end-group twist angle (deg)'); b.set_ylabel(r'lowest excited state (eV)')
b.legend(handles=[Line2D([], [], ls='none', marker='o', ms=3, color=BLUE, mew=0), Line2D([], [], ls='none', marker='o', ms=3, mfc='white', mec=BLUE, mew=0.5),
                  Rectangle((0, 0), 1, 1, color=SKY, alpha=0.5, lw=0), Line2D([], [], ls='none', marker='D', ms=3.5, color=CRIM, mew=0), Line2D([], [], color=TEAL, lw=0.8)],
         labels=[r'film molecule, bright ($f>0.5$)', r'film molecule, dark ($f<0.5$)', r'film state 1, certified: 1.495 $\pm$ 0.040 eV',
                 r'Pratik et al., twisted Y6 (85$^\circ$ twist)', r'Pratik et al., mean $^1$LE$_1$'], loc='upper center', bbox_to_anchor=(0.42, -0.2), ncol=2, columnspacing=1.2)
lab(b, 'b', -0.14)
nst.save(fig, 'cmp_y6')
print('frac>60', (ta > 60).mean(), 'n>60', (ta > 60).sum(), 'min E', E.min(), 'at', tt[np.argmin(E)], 'f', f[np.argmin(E)])
