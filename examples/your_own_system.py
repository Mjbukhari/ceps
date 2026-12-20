"""Use CEPS on your own aggregate with PySCF.

The example is an ethylene trimer at wB97X/6-31G so that it runs in about a minute. For a
real film replace the geometry, use the functional of your choice (the paper uses
wB97X/6-31G) and compute a few training pairs instead of all of them.
"""
import numpy as np

from ceps import Certificate, PairHamiltonian, PairBlockModel
from ceps.constants import HARTREE_TO_MEV
from ceps.descriptors import monomer_properties, pair_descriptors
from ceps.io.pyscf_dimer import monomer_tda, pair_block
from ceps.monomer import rotate_monomer

ETHYLENE = [("C", (0, 0, 0.667)), ("C", (0, 0, -0.667)), ("H", (0, 0.923, 1.238)),
            ("H", (0, -0.923, 1.238)), ("H", (0, 0.923, -1.238)), ("H", (0, -0.923, -1.238))]
XC, BASIS = "wb97x", "6-31g"

# one sign-fixed reference monomer per species, placed on every site by rotation
ref = monomer_tda(ETHYLENE, basis=BASIS, xc=XC, n_le=2)
shifts = [np.array([0.0, 0, 0]), np.array([3.8, 0.0, 0]), np.array([1.9, 3.4, 0.2])]
monos = [rotate_monomer(ref, [(s, tuple(np.array(x) + t)) for s, x in ETHYLENE]) for t in shifts]
props = [monomer_properties(m) for m in monos]
pairs = [(0, 1), (0, 2), (1, 2)]
desc = {p: pair_descriptors(monos[p[0]], monos[p[1]], props[p[0]], props[p[1]], ("ethylene", "ethylene"))
        for p in pairs}

# reference blocks for the pairs you can afford (here: all three, for illustration)
results = {p: pair_block(monos[p[0]], monos[p[1]], xc=XC) for p in pairs}
for p, r in results.items():
    print(p, "captured weights", np.round(r.captured, 3))     # the paper requires >= 0.95
blocks = {p: r.H for p, r in results.items()}

ham = PairHamiltonian(species=["ethylene"] * 3, le_energies=np.tile(ref.e * HARTREE_TO_MEV, (3, 1)),
                      pairs=np.array(pairs), blocks=np.array([blocks[p] for p in pairs]),
                      computed=np.ones(3, bool))
ham.save("ethylene_trimer.h5")
print("lowest states (meV):", np.round(np.linalg.eigvalsh(ham.assemble())[:3], 1))

# With many pairs: fit PairBlockModel on the computed ones, predict the rest with error bars,
# and let Certificate tell you which pair to compute next, e.g.
#   model = PairBlockModel(["ethylene"], n_le=2).fit(desc, train_blocks)
#   eps, rms = model.error_bars()
#   ...build PairHamiltonian with errors=eps for predicted pairs...
#   Certificate(ham).top_pairs(5)
