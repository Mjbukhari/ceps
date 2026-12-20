"""Reader for the Ren, Chen and Liu (JPCL 2025) aggregate Hamiltonians.

Needs the figshare data (scripts/download_ren2025.py) in data/ren2025 or $CEPS_REN_DATA.
"""
import os

import numpy as np
import pytest

from conftest import REN_DIR

pytestmark = pytest.mark.rendata
pd = pytest.importorskip("pandas")


def _dir(name):
    for d in (os.path.join(REN_DIR, name), REN_DIR):
        if os.path.isdir(d) and any(f.endswith("-pred-h.csv") for f in os.listdir(d)):
            return d
    pytest.skip(f"Ren, Chen and Liu data ({name}) not found")


def test_network_starting_errors():
    from ceps.io.ren import lowest_error, read_aggregates
    a = read_aggregates(_dir("oos-perylene"), "oPrTet")
    assert a.predicted.shape == (500, 16, 16)
    assert round(lowest_error(a.predicted, a.reference).mean(), 2) == 17.83   # paper, Table 9, k = 0
    b = read_aggregates(_dir("oos-tetracene"), "oTtTri")
    assert round(lowest_error(b.predicted, b.reference).mean(), 2) == 14.97   # paper, Appendix C


def test_conversion_to_pair_hamiltonian():
    from ceps.io.ren import read_aggregates
    a = read_aggregates(_dir("oos-perylene"), "oPrTet")
    h = a.to_pair_hamiltonian(3, "reference")
    assert h.n_pairs == 6 and h.dim == 16
    assert np.allclose(np.linalg.eigvalsh(h.assemble()), np.linalg.eigvalsh(a.reference[3]))
    d = h.distances()["atom"]
    assert d.min() > 1.5 and d.max() < 15          # Angstrom
