import sys, json, glob, numpy as np
sys.path.insert(0,'/home/user/work/code')
import exciton_pairs as ep
SHEETS = {'sheet1': (10, 5, 0.30, 1)}
NOISE_POS, NOISE_ANG, MIN_CONTACT = 0.03, 1.0, 2.15
def build_sheet(name='sheet1'):
    na, nb, frac, seed = SHEETS[name]
    rng = np.random.default_rng(seed)
    species = np.where(rng.random(2 * na * nb) < frac, 4, 5)
    for _ in range(200):
        mols = ep.herringbone_sheet(na, nb, species=list(species), rng=rng, noise_pos=NOISE_POS, noise_ang_deg=NOISE_ANG)
        pairs = ep.pair_list(mols)
        if min(p['dall'] for p in pairs) >= MIN_CONTACT:
            return mols, pairs
def kind(mols, p):
    return ''.join(sorted('PT'[mols[x]['n_rings'] == 4] for x in (p['i'], p['j'])))
