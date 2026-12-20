"""PySCF reader on an ethylene dimer (runs in about a minute)."""
import numpy as np
import pytest

pytestmark = pytest.mark.pyscf
pytest.importorskip("pyscf")

ETHYLENE = [("C", (0, 0, 0.667)), ("C", (0, 0, -0.667)), ("H", (0, 0.923, 1.238)),
            ("H", (0, -0.923, 1.238)), ("H", (0, 0.923, -1.238)), ("H", (0, -0.923, -1.238))]


def rot(ax, ang):
    ax = np.array(ax, float); ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def move(atoms, R, t):
    return [(s, tuple(np.array(x) @ R.T + t)) for s, x in atoms]


@pytest.fixture(scope="module")
def ref():
    from ceps.io.pyscf_dimer import monomer_tda
    return monomer_tda(ETHYLENE, basis="6-31g", xc="hf", n_le=2)


def test_rotation_and_gauge_invariance(ref):
    """Rigidly moving the whole dimer leaves the diabatic block unchanged (same gauge)."""
    from ceps.io.pyscf_dimer import pair_block
    from ceps.monomer import rotate_monomer
    A = move(ETHYLENE, rot([1, 0.2, 0], 0.3), np.zeros(3))
    B = move(ETHYLENE, rot([0, 1, 0.3], 0.5), np.array([3.8, 0.4, 0.2]))
    r1 = pair_block(rotate_monomer(ref, A), rotate_monomer(ref, B), xc="hf")
    G, g = rot([0.3, 0.7, 0.2], 1.1), np.array([1.0, -2.0, 0.5])
    r2 = pair_block(rotate_monomer(ref, move(A, G, g)), rotate_monomer(ref, move(B, G, g)), xc="hf")
    assert r1.H.shape == (6, 6) and np.allclose(r1.H, r1.H.T)
    assert r1.captured[:4].min() > 0.9                 # LE states (CIS puts ethylene CT states high)
    assert np.abs(r1.H - r2.H).max() < 1e-2           # meV
    assert np.abs(r1.H[0, 4]) > 1.0                    # LE-CT coupling present at contact


def test_missing_ct_states_raise(ref):
    """If the dimer states miss a reference configuration the reader says so, not NaN."""
    from ceps.io.pyscf_dimer import pair_block
    from ceps.monomer import rotate_monomer
    B = move(ETHYLENE, np.eye(3), np.array([12.0, 0, 0]))
    with pytest.raises(ValueError, match="n_extra"):
        pair_block(ref, rotate_monomer(ref, B), xc="hf", n_extra=0)
