import numpy as np
import pytest

from ceps import PairHamiltonian
from conftest import toy_hamiltonian


def manual_assembly(h):
    """Independent assembly straight from the definition in the paper."""
    nl, N = h.n_le, h.dim
    H = np.zeros((N, N))
    for m in range(h.n_sites):
        for k in range(nl):
            H[m * nl + k, m * nl + k] = h.le_energies[m, k]
    for n, (i, j) in enumerate(h.pairs):
        B = h.blocks[n]
        a = [i * nl + k for k in range(nl)]; b = [j * nl + k for k in range(nl)]
        g = a + b + [h.n_le_states + 2 * n, h.n_le_states + 2 * n + 1]
        H[np.ix_(a, a)] += B[:nl, :nl] - np.diag(h.le_energies[i])
        H[np.ix_(b, b)] += B[nl:2 * nl, nl:2 * nl] - np.diag(h.le_energies[j])
        for r in range(2 * nl + 2):
            for c in range(2 * nl + 2):
                if (r < nl and c < nl) or (nl <= r < 2 * nl and nl <= c < 2 * nl):
                    continue
                H[g[r], g[c]] = B[r, c]
    return H


def test_assembly_matches_definition():
    h = toy_hamiltonian()
    assert np.allclose(h.assemble(), manual_assembly(h))
    assert h.dim == 4 * 2 + 2 * 6


def test_ct_couplings_and_indices():
    h = toy_hamiltonian(coupled_ct=True)
    H = h.assemble()
    nl = h.n_le_states
    assert H[nl, nl + 3] == H[nl + 3, nl] == 15.0
    idx = h.ct_index()
    assert idx[(0, 1)] == nl and idx[(1, 0)] == nl + 1
    assert list(h.global_indices(0)) == [0, 1, 2, 3, nl, nl + 1]


@pytest.mark.parametrize("ext", [".npz", ".h5"])
def test_roundtrip(tmp_path, ext):
    if ext == ".h5":
        pytest.importorskip("h5py")
    h = toy_hamiltonian(err=1.0, coupled_ct=True)
    h.meta["method"] = "toy"
    f = str(tmp_path / ("ham" + ext))
    h.save(f)
    g = PairHamiltonian.load(f)
    assert np.allclose(g.assemble(), h.assemble())
    assert np.allclose(g.errors, h.errors) and np.allclose(g.scales, h.scales)
    assert list(g.species) == list(h.species) and g.meta["method"] == "toy"
    assert np.array_equal(g.computed, h.computed)


def test_replace_block_and_validation():
    h = toy_hamiltonian(err=2.0)
    B = h.blocks[1].copy(); B[4, 4] += 7
    h.replace_block(1, B)
    assert h.computed[1] and not np.any(h.errors[1])
    with pytest.raises(ValueError):
        PairHamiltonian(species=["a", "b"], le_energies=[[1, 2], [1, 2]], pairs=[(1, 0)], blocks=np.eye(6))
    with pytest.raises(ValueError):
        h.replace_block(0, np.triu(np.ones((6, 6))))
