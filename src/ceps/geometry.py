"""Geometry helpers: idealized acenes, herringbone monolayers and pair lists.

Adapted from the pair-calculation code used for the paper (``exciton_pairs.py``), so the
pentacene:tetracene blend of the paper is rebuilt bit for bit by :func:`blend_sheet`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

CC, CH = 1.40, 1.08


def acene(n_rings: int):
    """Idealized planar acene (long axis x, short axis y, plane z = 0), centred.

    Returns carbon and hydrogen coordinates (Angstrom).
    """
    dx = 2 * CC * math.cos(math.radians(30))
    hx, hy = CC * math.cos(math.radians(30)), CC * 0.5
    C, H = [], []
    xs = [k * dx for k in range(n_rings)]
    for x0 in xs:
        for s in (+1, -1):
            C.append((x0, s * CC, 0.0))
            H.append((x0, s * (CC + CH), 0.0))
    for j in range(n_rings + 1):
        xb = j * dx - hx
        for s in (+1, -1):
            C.append((xb, s * hy, 0.0))
    for xb, sgn in ((-hx, -1), (n_rings * dx - hx, +1)):
        for s in (+1, -1):
            d = np.array([sgn * math.cos(math.radians(30)), s * 0.5])
            H.append((xb + CH * d[0], s * hy + CH * d[1], 0.0))
    C, H = np.array(C), np.array(H)
    cen = C.mean(0)
    return C - cen, H - cen


def place(C, H, center, long_axis, short_axis):
    """Place a monomer built in its own frame at ``center`` with the given axes."""
    l = np.asarray(long_axis, float); l /= np.linalg.norm(l)
    s = np.asarray(short_axis, float); s -= s.dot(l) * l; s /= np.linalg.norm(s)
    nrm = np.cross(l, s)
    R = np.stack([l, s, nrm], 1)
    return C @ R.T + center, H @ R.T + center


def herringbone_sheet(na, nb, a=5.96, b=7.60, half_angle_deg=27.0, species=None, rng=None,
                      noise_pos=0.0, noise_ang_deg=0.0) -> List[Dict]:
    """Monolayer of standing acenes in a herringbone cell (two molecules per cell).

    ``species`` gives the number of rings of every site (length ``2 * na * nb``).
    """
    nsite = 2 * na * nb
    if species is None:
        species = [5] * nsite
    rng = rng or np.random.default_rng(0)
    mols, k = [], 0
    for i in range(na):
        for j in range(nb):
            for sub in (0, 1):
                cen = np.array([i * a + sub * a / 2, j * b + sub * b / 2, 0.0])
                ang = math.radians(half_angle_deg if sub == 0 else -half_angle_deg)
                ang += math.radians(noise_ang_deg) * rng.standard_normal()
                short = np.array([math.sin(ang), math.cos(ang), 0.0])
                long_ = np.array([0.0, 0.0, 1.0])
                tilt = math.radians(noise_ang_deg) * 0.25 * rng.standard_normal(2)
                long_ = long_ + np.array([tilt[0], tilt[1], 0.0])
                cen = cen + noise_pos * rng.standard_normal(3)
                C0, H0 = acene(species[k])
                C, Hh = place(C0, H0, cen, long_, short)
                mols.append(dict(id=k, n_rings=int(species[k]), C=C, H=Hh, center=cen))
                k += 1
    return mols


def _min_dist(A, B) -> float:
    d = A[:, None, :] - B[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).min())


def pair_list(mols: Sequence[Dict], cc_cut: float = 5.5, com_cut: float = 14.0) -> List[Dict]:
    """Interacting pairs: closest carbon-carbon distance below ``cc_cut`` (Angstrom).

    Each entry has ``i, j, dcc`` (closest C-C), ``dall`` (nearest atom, H included) and
    ``dcom`` (centre distance).
    """
    pairs = []
    for i in range(len(mols)):
        for j in range(i + 1, len(mols)):
            if np.linalg.norm(mols[i]["center"] - mols[j]["center"]) > com_cut:
                continue
            dcc = _min_dist(mols[i]["C"], mols[j]["C"])
            if dcc < cc_cut:
                dall = _min_dist(np.vstack([mols[i]["C"], mols[i]["H"]]), np.vstack([mols[j]["C"], mols[j]["H"]]))
                pairs.append(dict(i=i, j=j, dcc=dcc, dall=dall,
                                  dcom=float(np.linalg.norm(mols[i]["center"] - mols[j]["center"]))))
    return pairs


def atoms_of(mols: Sequence[Dict], idx: Sequence[int]):
    """PySCF-style atom list ``[(symbol, (x, y, z)), ...]`` for molecules ``idx``."""
    out = []
    for m in idx:
        out += [("C", tuple(x)) for x in mols[m]["C"]]
        out += [("H", tuple(x)) for x in mols[m]["H"]]
    return out


def blend_sheet(na=10, nb=5, tetracene_fraction=0.30, seed=1, noise_pos=0.03, noise_ang_deg=1.0,
                min_contact=2.15):
    """The pentacene:tetracene herringbone blend of the paper (100 sites, 341 pairs)."""
    rng = np.random.default_rng(seed)
    species = np.where(rng.random(2 * na * nb) < tetracene_fraction, 4, 5)
    for _ in range(200):
        mols = herringbone_sheet(na, nb, species=list(species), rng=rng, noise_pos=noise_pos,
                                 noise_ang_deg=noise_ang_deg)
        pairs = pair_list(mols)
        if min(p["dall"] for p in pairs) >= min_contact:
            return mols, pairs
    raise RuntimeError("no sheet without close contacts")


ACENE_NAMES = {2: "naphthalene", 3: "anthracene", 4: "tetracene", 5: "pentacene"}
