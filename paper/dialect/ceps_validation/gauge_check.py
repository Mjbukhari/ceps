import sys, pickle, numpy as np
D = pickle.load(open(sys.argv[1], 'rb')); F, G = pickle.load(open(sys.argv[2], 'rb')); mols, pairs = pickle.load(open(sys.argv[3], 'rb'))
Ha, le, ct = D['H'], D['le'], D['ct']
from collections import defaultdict
st = defaultdict(lambda: [0, 0])
for p in pairs:
    i, j = p['i'], p['j']; f = F[(i, j)]; ki, kj = mols[i]['n_rings'], mols[j]['n_rings']
    for s in (0, 1):
        for (r, cidx, x, role, a, b) in ((le[(i, s)], ct[(i, j)], f['eA'][s], 'e', ki, kj), (le[(i, s)], ct[(j, i)], f['hA'][s], 'h', ki, kj),
                                       (le[(j, s)], ct[(i, j)], f['hB'][s], 'h', kj, ki), (le[(j, s)], ct[(j, i)], f['eB'][s], 'e', kj, ki)):
            v = Ha[r, cidx]
            if abs(v) > 3 and abs(x) > 1e-4:
                k = (s, role, a, b); st[k][0] += np.sign(v) == np.sign(x); st[k][1] += 1
for k in sorted(st): print('LE%d %s-transfer LE on %d-ring, partner %d-ring: sign agree %d / %d' % (k + tuple(st[k])))
