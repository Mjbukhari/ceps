"""The pentacene:tetracene herringbone blend of the paper.

100 sites (70 pentacene, 30 tetracene), 341 pairs, 27 TDDFT pair blocks
(wB97X/6-31G TDA, projection diabatization; 24 training + 3 blind pairs).

The raw files live in ``data/blend`` of the repository (or a directory given by
``data_dir`` / the ``CEPS_DATA`` environment variable):

* ``pairs/pair_iiii_jjjj.npz``: pair blocks (Hartree) written by the pair code;
* ``ref_mono_4rings.npz``, ``ref_mono_5rings.npz``: sign-fixed reference monomers;
* ``split.json``: training and blind pairs.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..constants import HARTREE_TO_MEV
from ..geometry import ACENE_NAMES, acene, atoms_of, blend_sheet
from ..hamiltonian import PairHamiltonian
from ..models import PairBlockModel

Pair = Tuple[int, int]


def default_data_dir() -> str:
    env = os.environ.get("CEPS_DATA")
    if env:
        return os.path.join(env, "blend") if os.path.isdir(os.path.join(env, "blend")) else env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "..", "..", "data", "blend"))


def reference_atoms(n_rings: int):
    C0, H0 = acene(n_rings)
    return [("C", tuple(x)) for x in C0] + [("H", tuple(x)) for x in H0]


@dataclass
class BlendDataset:
    mols: list
    pair_list: list
    blocks: Dict[Pair, np.ndarray]          # meV
    train: List[Pair]
    blind: List[Pair]
    ref_monomers: dict                       # n_rings -> Monomer (reference frame)
    _desc: Optional[Dict[Pair, dict]] = field(default=None, repr=False)
    _props: Optional[list] = field(default=None, repr=False)

    @property
    def species(self) -> List[str]:
        return [ACENE_NAMES[m["n_rings"]] for m in self.mols]

    @property
    def species_order(self) -> List[str]:
        return ["pentacene", "tetracene"]

    @property
    def pairs(self) -> List[Pair]:
        return [(p["i"], p["j"]) for p in self.pair_list]

    def pair_type(self, k: Pair) -> str:
        return "".join(sorted("PT"[self.mols[x]["n_rings"] == 4] for x in k))

    def le_energies(self) -> np.ndarray:
        return np.array([self.ref_monomers[m["n_rings"]].e * HARTREE_TO_MEV for m in self.mols])

    def monomers(self):
        """Reference orbitals rotated onto every site."""
        from ..monomer import rotate_monomer
        return [rotate_monomer(self.ref_monomers[m["n_rings"]], atoms_of(self.mols, [n]))
                for n, m in enumerate(self.mols)]

    def descriptors(self) -> Dict[Pair, dict]:
        """Descriptors of all 341 pairs (needs PySCF; about 15 s)."""
        if self._desc is None:
            from ..descriptors import monomer_properties, pair_descriptors
            monos = self.monomers()
            props = [monomer_properties(m) for m in monos]
            self._props = props
            sp = self.species
            self._desc = {}
            for p in self.pair_list:
                i, j = p["i"], p["j"]
                d = pair_descriptors(monos[i], monos[j], props[i], props[j], (sp[i], sp[j]))
                d["d_com"], d["d_atom"] = p["dcom"], p["dall"]   # distances of the pair list
                self._desc[(i, j)] = d
        return self._desc

    def model(self, train: Optional[List[Pair]] = None) -> PairBlockModel:
        train = self.train if train is None else train
        return PairBlockModel(self.species_order, n_le=2).fit(self.descriptors(), {k: self.blocks[k] for k in train})

    def long_range_couplings(self, model: PairBlockModel, rel_error: float = 0.10) -> np.ndarray:
        """Excitonic couplings between molecules outside the pair list (paper, Section 3).

        ``J_st = c_s c_t J^c_st`` with ``J^c`` the Coulomb coupling of the Mulliken transition
        charges. ``c_0^2`` is the coefficient of ``J^c`` in the fitted J model; for higher LE
        states ``c_s^2`` is the ratio of the TDA transition dipole to the dipole of the
        transition charges. Error bars are ``rel_error`` times the value; scales are zero.
        Rows as in ``PairHamiltonian.le_couplings``.
        """
        from ..descriptors import transition_charge_couplings
        self.descriptors()
        props = self._props
        n_le = model.n_le
        c0 = float(model.weights[(0, n_le)][1])
        listed = set(self.pairs)
        rows = []
        for i in range(len(self.mols)):
            ci = np.sqrt([c0] + list(props[i]["dipole_ratio"][1:n_le]))
            for j in range(i + 1, len(self.mols)):
                if (i, j) in listed:
                    continue
                cj = np.sqrt([c0] + list(props[j]["dipole_ratio"][1:n_le]))
                J = np.outer(ci, cj) * transition_charge_couplings(props[i], props[j])[:n_le, :n_le]
                for k in range(n_le):
                    for l in range(n_le):
                        rows.append((i, j, k, l, J[k, l], rel_error * abs(J[k, l]), 0.0))
        return np.array(rows, float)

    def film(self, model: Optional[PairBlockModel] = None, eps=None, rms=None,
             long_range: bool = True) -> PairHamiltonian:
        """Film Hamiltonian: TDDFT blocks for the 27 computed pairs (zero error bars),
        model predictions with LOO error bars for the other 314, and (``long_range``)
        scaled transition-charge couplings between all molecules outside the pair list."""
        model = model or self.model()
        if eps is None or rms is None:
            eps, rms = model.error_bars()
        desc = self.descriptors()
        P = self.pairs
        blocks, errs, scl, comp = [], [], [], []
        for k in P:
            if k in self.blocks:
                blocks.append(self.blocks[k]); errs.append(np.zeros_like(eps)); scl.append(np.zeros_like(rms)); comp.append(True)
            else:
                blocks.append(model.predict(desc[k])); errs.append(eps); scl.append(rms); comp.append(False)
        xyz = np.vstack([np.vstack([m["C"], m["H"]]) for m in self.mols])
        site = np.concatenate([[n] * (len(m["C"]) + len(m["H"])) for n, m in enumerate(self.mols)])
        sym = np.concatenate([["C"] * len(m["C"]) + ["H"] * len(m["H"]) for m in self.mols])
        return PairHamiltonian(species=self.species, le_energies=self.le_energies(), pairs=np.array(P),
                               blocks=np.array(blocks), errors=np.array(errs), scales=np.array(scl),
                               computed=np.array(comp),
                               pair_d_com=np.array([p["dcom"] for p in self.pair_list]),
                               pair_d_atom=np.array([p["dall"] for p in self.pair_list]),
                               atom_xyz=xyz, atom_site=site, atom_symbol=sym,
                               le_couplings=self.long_range_couplings(model) if long_range else None,
                               meta=dict(system="pentacene:tetracene herringbone blend",
                                         reference="wB97X/6-31G TDA, projection diabatization, PySCF",
                                         model="CEPS linear Delta-models, LOO error bars"))


def load_blend(data_dir: Optional[str] = None) -> BlendDataset:
    """Load the blend data and rebuild the film geometry."""
    from ..monomer import Monomer
    data_dir = data_dir or default_data_dir()
    files = sorted(glob.glob(os.path.join(data_dir, "pairs", "pair_*.npz")))
    if not files:
        raise FileNotFoundError(f"no blend pair files in {data_dir}/pairs (set CEPS_DATA)")
    blocks = {}
    for f in files:
        n = os.path.basename(f)
        blocks[(int(n[5:9]), int(n[10:14]))] = np.asarray(np.load(f)["H"], float) * HARTREE_TO_MEV
    split = json.load(open(os.path.join(data_dir, "split.json")))
    blind = [tuple(x) for x in split["blind"]]
    train = sorted(k for k in blocks if k not in blind)
    refs = {n: Monomer.from_npz(os.path.join(data_dir, f"ref_mono_{n}rings.npz"), atoms=reference_atoms(n),
                                basis="6-31g") for n in (4, 5)}
    mols, pl = blend_sheet()
    return BlendDataset(mols=mols, pair_list=pl, blocks=blocks, train=train, blind=blind, ref_monomers=refs)
