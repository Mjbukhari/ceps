import sys, numpy as np, pickle
codedir, out, na, nb = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, codedir)
import exciton_pairs as ep
rng = np.random.default_rng(7)
species = np.where(rng.random(2*na*nb) < 0.30, 4, 5)
for _ in range(500):
    mols = ep.herringbone_sheet(na, nb, species=list(species), rng=rng, noise_pos=0.03, noise_ang_deg=1.0)
    pairs = ep.pair_list(mols)
    if min(p['dall'] for p in pairs) >= 2.15: break
print(len(mols), 'mols', len(pairs), 'pairs')
pickle.dump((mols, pairs), open(out + '/sheet.pkl', 'wb'))
with open(out + '/sheet.xyz', 'w') as f:
    f.write(f"{sum(len(m['C'])+len(m['H']) for m in mols)}\nblend {len(mols)}\n")
    for m in mols:
        for x in m['C']: f.write('C %.6f %.6f %.6f\n' % tuple(x))
        for x in m['H']: f.write('H %.6f %.6f %.6f\n' % tuple(x))
