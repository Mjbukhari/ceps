import sys, json; sys.path.insert(0, '/home/user/figs')
from style import *
import matplotlib.pyplot as plt, numpy as np
RB = json.load(open('/home/user/runs/longJ.json'))['longJ']['selection']
n = [0, 20, 40, 80]
rows = {'certificate': (RB['cert']['curve'], CERT, 'o', '-'), 'centre-of-mass distance': (RB['com']['curve'], COM, 's', (0, (1.5, 1))),
        'nearest-atom distance': (RB['atom']['curve'], NEAR, 'D', (0, (4, 1.5))), 'random (50 orders)': (RB['random']['curve'], '#999', '^', '-')}
fig, axs = plt.subplots(1, 2, figsize=(SC1, 2.75), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.38))
ax = axs[0]
for lab, (v, c, m, ls) in rows.items(): ax.plot(range(len(v)), v, marker=m, markevery=n, color=c, ls=ls, lw=1.3, ms=4.5, mfc=c if lab == 'certificate' else 'white', label=lab)
for thr in (100, 60, 40):
    k = RB['cert']['cross'][str(thr)]
    ax.axhline(thr, color='#BBB', lw=0.5, ls=':'); ax.plot([k, k], [0, thr], color=CERT, lw=0.6, ls=':')
    ax.text(k - 1.0, thr - 22, '%d' % k, color=CERT, fontsize=6.3, ha='right')
ax.set_xlabel('predicted pairs recomputed by TDDFT, $n$'); ax.set_ylabel(r'worst-case bound on $E_1$--$E_3$ (meV)')
ax.set_xlim(-2, 82); ax.set_ylim(0, 170); ax.set_xticks([0, 20, 40, 60, 80])
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.2, handlelength=2.2, frameon=False, borderaxespad=0)
ax.text(-0.15, 1.13, r'\textbf{(a)}', transform=ax.transAxes, fontsize=9)
ax = axs[1]
v = [RB['n90']['cert'], RB['n90']['com'], RB['n90']['atom']]; ax.bar(range(3), v, 0.6, color=[CERT, COM, NEAR])
for i, y in enumerate(v): ax.text(i, y + 6, str(y), ha='center', fontsize=6.5)
ax.set_xticks(range(3)); ax.set_xticklabels(['certificate', 'centre\nof mass', 'nearest\natom'], fontsize=6.5); ax.tick_params(axis='x', top=False, length=0)
ax.set_ylabel(r'pairs for 90\% of the uncertainty'); ax.set_ylim(0, 300)
ax.text(-0.3, 1.13, r'\textbf{(b)}', transform=ax.transAxes, fontsize=9)
save(fig, 'fig7_curve')
