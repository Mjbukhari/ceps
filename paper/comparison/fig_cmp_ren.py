# Ren, Chen and Liu aggregates: their network against CEPS corrections, in the style of their Fig. 4.
import sys, json; sys.path.insert(0, '/mnt/project-files/excitons-rewrite/figures_ncs/code')
from nst import *
import nst
nst.OUT = '/mnt/project-files/excitons-rewrite/figures_ncs/comparison'
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'ren_compare.json'))
cols = [GREY, SKY, BLUE]; names = ['network (Ren et al.)', 'CEPS, 1 pair recomputed', 'CEPS, 2 pairs recomputed']
fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.28))
t = R['oPrTet']['err']; x = np.arange(4); wd = 0.26
for i, k in enumerate(['0', '1', '2']):
    a.bar(x + (i - 1) * wd, t[k], wd * 0.92, color=cols[i], lw=0, label=names[i])
a.set_xticks(x); a.set_xticklabels([r'S$_1$', r'S$_2$', r'S$_3$', r'S$_4$'])
a.set_ylabel('mean absolute error (meV)'); a.set_xlabel('perylene tetramers, excited state')
a.set_ylim(0, 19); a.legend(loc='upper right', bbox_to_anchor=(1.0, 1.02))
lab(a, 'a', -0.13)
sets = [('oPrTri', 'perylene\ntrimers'), ('oPrTet', 'perylene\ntetramers'), ('oTtTri', 'tetracene\ntrimers')]
x = np.arange(len(sets))
for i, k in enumerate(['0', '1', '2']):
    v = [np.mean(R[s]['err'][k]) for s, _ in sets]
    b.bar(x + (i - 1) * wd, v, wd * 0.92, color=cols[i], lw=0, label=names[i])
    for xx, vv in zip(x + (i - 1) * wd, v): b.text(xx, vv + 0.25, '%.1f' % vv, ha='center', va='bottom', fontsize=5.4)
b.set_xticks(x); b.set_xticklabels([f'{l}\n({R[s]["npairs"]} pairs each)' for s, l in sets])
b.set_ylabel(r'MAE over S$_1$--S$_4$ (meV)'); b.set_ylim(0, 17)
lab(b, 'b', -0.12)
nst.save(fig, 'cmp_ren')
