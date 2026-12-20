import numpy as np

from ceps import energy_window, pair_only_floor, select_ct
from conftest import toy_hamiltonian


def _split(h):
    K = list(range(h.n_le_states))
    return K, h.ct_pair_blocks()


def test_pair_floor_is_exact_without_interpair_coupling():
    h = toy_hamiltonian(n_sites=5, seed=3)
    H = h.assemble(); lam = np.linalg.eigvalsh(H)
    K, Q = _split(h)
    w = energy_window(H, K, Q, (0, 1, 2), "pair")
    assert np.allclose(w.lower, lam[:3], atol=1e-7)
    assert np.all(w.upper >= lam[:3] - 1e-9)


def test_windows_contain_eigenvalues_with_coupled_ct():
    for seed in range(5):
        h = toy_hamiltonian(n_sites=4, seed=seed, coupled_ct=True)
        H = h.assemble(); lam = np.linalg.eigvalsh(H)
        K, Q = _split(h)
        K = K + list(Q[0]); Q = Q[1:]
        for floor in ("pair", "scalar", "pair_only"):
            w = energy_window(H, K, Q, (0, 1, 2), floor)
            assert np.all(w.lower <= lam[:3] + 1e-7), floor
            assert np.all(lam[:3] <= w.upper + 1e-7), floor


def test_pair_only_floor_is_a_floor():
    rng = np.random.default_rng(1)
    sizes = [2, 2, 2]
    HQ = np.zeros((6, 6))
    for a in (0, 2, 4):
        B = rng.normal(0, 30, (2, 2)); HQ[a:a + 2, a:a + 2] = 2500 + np.diag([0, 200]) + (B + B.T) / 2
    E = rng.normal(0, 40, (6, 6)); E = (E + E.T) / 2
    for a in (0, 2, 4):
        E[a:a + 2, a:a + 2] = 0
    c = pair_only_floor(HQ + E, sizes)
    assert c <= np.linalg.eigvalsh(HQ + E)[0] + 1e-8
    assert abs(pair_only_floor(HQ, sizes) - np.linalg.eigvalsh(HQ)[0]) < 1e-9


def test_select_ct_terminates_with_certified_width():
    h = toy_hamiltonian(n_sites=5, seed=2)
    H = h.assemble(); lam = np.linalg.eigvalsh(H)[:3]
    log = select_ct(H, range(h.n_le_states), h.ct_pair_blocks(), tau=0.5, per_step=1)
    last = log[-1]
    assert last["width"] <= 0.5 + 1e-9
    assert np.all(np.array(last["lower"]) <= lam + 1e-7) and np.all(lam <= np.array(last["upper"]) + 1e-7)
