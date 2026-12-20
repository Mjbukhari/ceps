import numpy as np

from ceps import Certificate, dorfler_mark, path_attribution, refine
from conftest import toy_hamiltonian


def test_first_order_bound_holds_for_small_errors():
    h = toy_hamiltonian(n_sites=4, seed=5, err=0.5)
    cert = Certificate(h, 3)
    rng = np.random.default_rng(0)
    H0 = h.assemble()
    for _ in range(20):
        g = h.copy()
        for n in range(g.n_pairs):
            E = rng.uniform(-1, 1, g.blocks[n].shape) * g.errors[n]
            g.blocks[n] += (E + E.T) / 2
        d = np.abs(np.linalg.eigvalsh(g.assemble())[:3] - np.linalg.eigvalsh(H0)[:3])
        assert np.all(d <= cert.bound + 0.05)


def test_selection_curve_and_rankings():
    h = toy_hamiltonian(n_sites=5, seed=1, err=1.0)
    cert = Certificate(h, 3)
    for by in ("certificate", "eta", "com", "atom", "random"):
        order = cert.ranking(by, seed=0)
        assert sorted(order) == list(range(len(cert.pairs)))
        b, s = cert.selection_curve(order)
        assert np.all(np.diff(b) <= 1e-12) and abs(b[-1]) < 1e-9 and b[0] == cert.bound.max()
    o = cert.ranking("eta")
    assert cert.pairs_for_fraction(o, 1.0) <= len(o)
    assert cert.pairs_for_fraction(o, 0.5) <= cert.pairs_for_fraction(cert.ranking("random", 0), 0.5)


def test_dorfler_and_refine_loop():
    eta = np.array([5.0, 1.0, 3.0, 1.0])
    assert sorted(dorfler_mark(eta, 0.7)) == [0, 2]
    h = toy_hamiltonian(n_sites=4, seed=7, err=1.0)
    truth = toy_hamiltonian(n_sites=4, seed=7, err=0.0)
    hist = refine(h, lambda i, j: truth.blocks[truth.pair_position(i, j)], per_step=2, max_steps=10)
    assert hist[-1]["n_computed"] == h.n_pairs and hist[-1]["bound"] == [0.0, 0.0, 0.0]


def test_path_identity():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(8, 8)); A = A + A.T + np.diag(np.arange(8) * 3.0)
    E = rng.normal(0, 0.05, (8, 8)); E = E + E.T
    exact = np.linalg.eigvalsh(A)[:3] - np.linalg.eigvalsh(A - E)[:3]
    assert np.allclose(path_attribution(A, E), exact, atol=1e-6)
