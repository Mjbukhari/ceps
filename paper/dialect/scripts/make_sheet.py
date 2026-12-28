import sys, numpy as np, pickle
codedir, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, codedir)
import run_pairs as rp
mols, pairs = rp.build_sheet('sheet1')
print(len(mols), 'mols', len(pairs), 'pairs', sum(m['n_rings']==5 for m in mols), 'pentacene')
pickle.dump((mols, pairs), open(out + '/sheet.pkl', 'wb'))
with open(out + '/blend100.xyz', 'w') as f:
    n = sum(len(m['C']) + len(m['H']) for m in mols)
    f.write(f'{n}\nblend sheet1 100 molecules\n')
    for m in mols:
        for x in m['C']: f.write('C %.6f %.6f %.6f\n' % tuple(x))
        for x in m['H']: f.write('H %.6f %.6f %.6f\n' % tuple(x))
