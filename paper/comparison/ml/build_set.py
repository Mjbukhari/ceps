# Pentacene film dataset for the ML comparison: dimer geometries, TDDFT couplings (gauge-aligned), CEPS couplings.
import sys, re, numpy as np, pickle, os
geodir, eet, parity, desc, out = sys.argv[1:6]
rows = [l.rstrip('\n').split('\t') for l in open(eet)][1:]
names = [r[1] for r in rows]; J = np.array([float(r[9]) for r in rows])
Z = np.load(parity); Jg, Jp = Z['Jg'], Z['Jp']
F = pickle.load(open(desc, 'rb'))
X = []; EL = []
for n in names:
    L = [l.split() for l in open(os.path.join(geodir, n, 'geometry.xyz')).read().splitlines()[2:] if l.strip()]
    e = [a[0] for a in L]; x = np.array([[float(v) for v in a[1:4]] for a in L])
    assert len(e) == 72 and e[:36].count('C') == 22 and e[36:].count('C') == 22, n
    X.append(x); EL.append([a == 'C' for a in e])
X = np.array(X)
pair = np.array([[int(m) for m in re.match(r'Dimer\d+_M(\d+)_M(\d+)', n).groups()] for n in names]) - 1
np.savez(out, X=X, isC=np.array(EL), J=J, Jg=Jg, Jp=Jp, JT=F['JT'], dJ=F['dJ'], pair=pair)
print(X.shape)
