import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BLEND_DIR = os.environ.get("CEPS_BLEND_DATA", os.path.join(HERE, "..", "data", "blend"))
REN_DIR = os.environ.get("CEPS_REN_DATA", os.path.join(HERE, "..", "data", "ren2025"))


def toy_hamiltonian(n_sites=4, n_le=2, seed=0, err=0.0, coupled_ct=False):
    """Small random LE/CT pair Hamiltonian (meV) for unit tests."""
    from ceps import PairHamiltonian
    rng = np.random.default_rng(seed)
    pairs = np.array([(i, j) for i in range(n_sites) for j in range(i + 1, n_sites)])
    d = 2 * n_le + 2
    le = 2000 + 100 * rng.random((n_sites, n_le))
    le.sort(1)
    blocks = []
    for i, j in pairs:
        B = rng.normal(0, 20, (d, d)); B = (B + B.T) / 2
        B[:n_le, :n_le] = np.diag(le[i]) + rng.normal(0, 5, (n_le, n_le))
        B[n_le:2 * n_le, n_le:2 * n_le] = np.diag(le[j]) + rng.normal(0, 5, (n_le, n_le))
        B[:2 * n_le, :2 * n_le] = (B[:2 * n_le, :2 * n_le] + B[:2 * n_le, :2 * n_le].T) / 2
        B[2 * n_le, 2 * n_le] = 2300 + 300 * rng.random()
        B[2 * n_le + 1, 2 * n_le + 1] = 2300 + 300 * rng.random()
        blocks.append(B)
    errs = np.full((len(pairs), d, d), err)
    ct = None
    if coupled_ct:
        nl = n_sites * n_le
        rows = [(nl + 0, nl + 3, 15.0), (nl + 1, nl + 4, -10.0)]
        ct = np.array(rows)
    return PairHamiltonian(species=["mol"] * n_sites, le_energies=le, pairs=pairs, blocks=np.array(blocks),
                           errors=errs, scales=errs / 2, computed=np.full(len(pairs), err == 0),
                           pair_d_com=np.arange(len(pairs), dtype=float) + 4, pair_d_atom=np.arange(len(pairs), dtype=float) + 2,
                           ct_couplings=ct)


@pytest.fixture(scope="session")
def blend_results():
    if not os.path.isdir(os.path.join(BLEND_DIR, "pairs")):
        pytest.skip("blend data not found")
    pytest.importorskip("pyscf")
    from ceps.reproduce import reproduce_blend
    return reproduce_blend(BLEND_DIR)
