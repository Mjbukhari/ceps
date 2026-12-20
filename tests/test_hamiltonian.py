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


def test_long_range_le_couplings():
    """Long-range LE-LE couplings outside the pair list enter H and the certificate."""
    import pytest
    from ceps import PairHamiltonian, Certificate
    from conftest import toy_hamiltonian
    base = toy_hamiltonian(n_sites=4, err=1.0)
    keep = [n for n, (i, j) in enumerate(base.pairs) if (i, j) != (0, 3)]
    h = PairHamiltonian(species=base.species, le_energies=base.le_energies, pairs=base.pairs[keep],
                        blocks=base.blocks[keep], errors=base.errors[keep], scales=base.scales[keep],
                        computed=base.computed[keep],
                        le_couplings=np.array([[0, 3, 0, 1, 12.5, 1.25, 0.5]]))
    H = h.assemble()
    assert H[0 * 2 + 0, 3 * 2 + 1] == H[3 * 2 + 1, 0] == 12.5
    h0 = h.copy(); h0.le_couplings = None
    D = H - h0.assemble()
    assert np.count_nonzero(D) == 2 and D[0, 7] == D[7, 0] == 12.5
    c, c0 = Certificate(h, 3), Certificate(h0, 3)
    X = c.vectors
    assert np.allclose(c.fixed_bound, 2 * np.abs(X[0]) * np.abs(X[7]) * 1.25)
    assert np.allclose(c.bound, c.contributions.sum(0) + c.fixed_bound)
    assert np.all(c.fixed_bound > 0) and np.allclose(c0.fixed_bound, 0)
    b, _ = c.selection_curve(c.ranking("certificate"))
    assert np.isclose(b[-1], c.fixed_bound.max())          # no pair recomputation removes it
    with pytest.raises(ValueError):
        PairHamiltonian(species=base.species, le_energies=base.le_energies, pairs=base.pairs,
                        blocks=base.blocks, le_couplings=np.array([[0, 1, 0, 0, 1.0, 0.1, 0.0]]))


def test_long_range_round_trip(tmp_path):
    from ceps import PairHamiltonian
    from conftest import toy_hamiltonian
    base = toy_hamiltonian(n_sites=3)
    h = PairHamiltonian(species=base.species, le_energies=base.le_energies, pairs=base.pairs[:2],
                        blocks=base.blocks[:2], le_couplings=np.array([[1, 2, 1, 0, -3.0, 0.3, 0.0]]))
    f = tmp_path / "h.npz"; h.save(str(f))
    g = PairHamiltonian.load(str(f))
    assert np.allclose(g.le_couplings, h.le_couplings) and np.allclose(g.assemble(), h.assemble())
