"""Walk through CEPS on the pentacene:tetracene blend of the paper.

Run from the repository root:  python examples/blend_walkthrough.py
Needs PySCF (for the descriptors): pip install -e ".[pyscf]"
"""
import numpy as np

from ceps import Certificate, select_ct
from ceps.datasets.blend import load_blend

# 1. Data: 27 TDDFT pair blocks (24 training, 3 blind) and the film geometry (100 sites, 341 pairs)
ds = load_blend()
print(f"{len(ds.mols)} molecules, {len(ds.pairs)} pairs, {len(ds.train)} training and {len(ds.blind)} blind pairs")

# 2. Delta-models on physical descriptors, with leave-one-out error bars
model = ds.model()
eps, rms = model.error_bars()
blind = model.test_errors(ds.descriptors(), {k: ds.blocks[k] for k in ds.blind})
print("blind-pair MAE per element class (meV):",
      {c: round(v["mae"], 1) for c, v in model.class_summary(blind).items()})

# 3. Film Hamiltonian: TDDFT blocks where computed, predictions with error bars elsewhere
ham = ds.film(model, eps, rms)
ham.save("blend_film.npz")            # the standard CEPS format
print("Hamiltonian dimension", ham.dim)

# 4. Certificate of the three lowest states
cert = Certificate(ham, n_states=3)
print("lowest states (eV):", np.round(cert.energies / 1000, 3))
print("worst-case bound (meV):", np.round(cert.bound, 1), " 95% band:", round(cert.band95, 1))

# 5. Which pairs to compute next: certificate against distance
for by in ("certificate", "com", "atom"):
    b, _ = cert.selection_curve(cert.ranking(by))
    print(f"  {by:12s} bound after 20/40/80 recomputed pairs: {b[20]:.0f} / {b[40]:.0f} / {b[80]:.0f} meV")
print("next five pairs to compute:", cert.top_pairs(5, by="certificate"))

# 6. CT truncation with certified energy windows: keep only the CT configurations that matter
log = select_ct(ham.assemble(), range(ham.n_le_states), ham.ct_pair_blocks(), states=(0, 1, 2), tau=1.0)
for ent in log[::3] + [log[-1]]:
    print(f"  {ent['n_ct']:3d} of {2 * ham.n_pairs} CT configurations kept: window width {ent['width']:.2f} meV")
