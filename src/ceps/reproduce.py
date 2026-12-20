"""Reproduce the blend numbers of the paper from the raw TDDFT pair blocks.

``python -m ceps.reproduce`` (or the ``ceps-reproduce`` command) prints every number;
``tests/test_paper_blend.py`` checks them against the manuscript.
"""
from __future__ import annotations

import json
import sys
from typing import Dict, Optional

import numpy as np

from .certificate import Certificate
from .datasets.blend import BlendDataset, load_blend
from .models import PairBlockModel, element_class
from .windows import select_ct


def element_accuracy(ds: BlendDataset) -> Dict:
    """Table 2 of the paper plus the blind-pair, CT-model and gauge checks."""
    model = ds.model()
    loo = model.loo_errors()
    eps, rms = model.error_bars(loo)
    blind = model.test_errors(ds.descriptors(), {k: ds.blocks[k] for k in ds.blind})
    cl = {}
    for e in model.elements:
        c = element_class(*e)
        d = cl.setdefault(c, dict(loo=[], bl=[], y=[]))
        d["loo"] += loo[e].tolist(); d["bl"] += blind[e].tolist(); d["y"] += [ds.blocks[k][e] for k in ds.train]
    classes = {c: dict(loo_mae=float(np.mean(np.abs(v["loo"]))), loo_max=float(np.max(np.abs(v["loo"]))),
                       blind_mae=float(np.mean(np.abs(v["bl"]))), range=[float(min(v["y"])), float(max(v["y"]))],
                       pct=float(100 * np.mean(np.abs(v["loo"])) / np.ptp(v["y"])))
               for c, v in cl.items()}
    allbl = np.concatenate([blind[e] for e in model.elements])
    inside = int(sum(abs(blind[e][n]) <= eps[e] for e in model.elements for n in range(len(ds.blind))))
    lect = [(0, 4), (0, 5), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)]
    mix = max(ds.blind, key=lambda k: max(abs(ds.blocks[k][e]) for e in lect))
    mi = sorted(ds.blind).index(mix)
    # CT model with type + hole-electron energy only (both CT directions share one fit)
    desc = ds.descriptors()

    def ct_rows(k):
        d = desc[k]
        return [((4, 4), np.r_[model.type_onehot(d["species_A"], d["species_B"]), d["Vhe_AB"]]),
                ((5, 5), np.r_[model.type_onehot(d["species_B"], d["species_A"]), d["Vhe_BA"]])]
    ct_err = []
    for k in ds.train:
        X, y = [], []
        for t in ds.train:
            if t != k:
                for e, x in ct_rows(t):
                    X.append(x); y.append(ds.blocks[t][e])
        w = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
        ct_err += [x @ w - ds.blocks[k][e] for e, x in ct_rows(k)]
    # gauge check: sign of LE-CT predictions (LOO for training pairs, blind for test pairs)
    same = total = big = big_same = 0
    for e in lect:
        pred = np.r_[loo[e] + np.array([ds.blocks[k][e] for k in ds.train]),
                     blind[e] + np.array([ds.blocks[k][e] for k in sorted(ds.blind)])]
        ref = np.r_[[ds.blocks[k][e] for k in ds.train], [ds.blocks[k][e] for k in sorted(ds.blind)]]
        total += len(ref); same += int(np.sum(np.sign(pred) == np.sign(ref)))
        m = np.abs(ref) > 1.0
        big += int(m.sum()); big_same += int(np.sum(np.sign(pred[m]) == np.sign(ref[m])))
    jsign = [int(np.sign(ds.blocks[k][0, 2]) == np.sign(ds.descriptors()[k]["Jc"])) for k in ds.blocks]
    return dict(
        classes=classes, eps=eps.tolist(), rms=rms.tolist(),
        blind_mae_all=float(np.mean(np.abs(allbl))), blind_inside=[inside, int(allbl.size)],
        mixed_pair=dict(pair=list(mix), lect_range=[float(min(abs(ds.blocks[mix][e]) for e in [(0, 4), (0, 5), (2, 4), (2, 5)])),
                                                    float(max(abs(ds.blocks[mix][e]) for e in lect))],
                        lect_maxerr=float(max(abs(blind[e][mi]) for e in lect))),
        ct_distance_only_loo_mae=float(np.mean(np.abs(ct_err))),
        gauge=dict(lect_total=total, lect_same_sign=same, lect_above_1meV=big, lect_above_1meV_same=big_same,
                   J_sign_matches_Jc=int(sum(jsign)), n_pairs=len(jsign),
                   min_abs_J=float(min(abs(ds.blocks[k][0, 2]) for k in ds.blocks))),
    )


def molecule_weights(ham, v):
    nL = ham.n_le_states
    wm = np.array([(v[ham.n_le * m: ham.n_le * (m + 1)] ** 2).sum() for m in range(ham.n_sites)])
    for (a, b), idx in ham.ct_index().items():
        wm[a] += v[idx] ** 2 / 2; wm[b] += v[idx] ** 2 / 2
    return wm


def film_and_selection(ds: BlendDataset, n_random: int = 50, seed: int = 0) -> Dict:
    """Lowest states of the film, the certificate and the selection table (Table 3)."""
    ham = ds.film()
    cert = Certificate(ham, 3)
    short = ds.film(long_range=False)
    lr = ham.le_couplings
    J00 = np.abs(lr[(lr[:, 2] == 0) & (lr[:, 3] == 0), 4])
    long_range = dict(n_site_pairs=int(len(J00)), n_above_5meV=int((J00 > 5).sum()), max_abs=float(np.abs(lr[:, 4]).max()),
                      shift=(cert.energies - np.linalg.eigvalsh(short.assemble())[:3]).tolist(),
                      fixed_bound=cert.fixed_bound.tolist())
    states = []
    for s in range(3):
        v = cert.vectors[:, s]
        wm = molecule_weights(ham, v)
        top = np.argsort(-wm)[:15]
        states.append(dict(E=float(cert.energies[s]), ct=float((v[ham.n_le_states:] ** 2).sum()),
                           pr=float(1 / (wm ** 2).sum()),
                           pentacene_in_top15=int(sum(ham.species[m] == "pentacene" for m in top))))
    sel = {}
    for name in ("certificate", "com", "atom"):
        b, s = cert.selection_curve(cert.ranking(name))
        sel[name] = dict(at={n: float(b[n]) for n in (0, 20, 40, 80)}, band40=float(s[40]),
                         cross={t: (int(np.argmax(b < t)) if (b < t).any() else None) for t in (100, 60, 40)})
    rng = np.random.default_rng(seed)
    R, RB = [], []
    for _ in range(n_random):
        b, s = cert.selection_curve(rng.permutation(len(cert.pairs)))
        R.append(b); RB.append(s)
    R, RB = np.mean(R, 0), np.mean(RB, 0)
    sel["random"] = dict(at={n: float(R[n]) for n in (0, 20, 40, 80)}, band40=float(RB[40]))
    eta_order = cert.ranking("eta")
    top20 = [tuple(ham.pairs[cert.pairs[q]]) for q in eta_order[:20]]
    closest = sorted(ds.pair_list, key=lambda p: p["dall"])[:20]
    return dict(
        states=states, bound_states=cert.bound.tolist(), long_range=long_range, band95=cert.band95, n_predicted=len(cert.pairs),
        selection=sel,
        n50=cert.pairs_for_fraction(eta_order, 0.5),
        n90=dict(certificate=cert.pairs_for_fraction(eta_order, 0.9),
                 com=cert.pairs_for_fraction(cert.ranking("com"), 0.9),
                 atom=cert.pairs_for_fraction(cert.ranking("atom"), 0.9)),
        top20_types={t: sum(ds.pair_type(k) == t for k in top20) for t in ("PP", "PT", "TT")},
        closest20=dict(types={t: sum(ds.pair_type((p["i"], p["j"])) == t for p in closest) for t in ("PP", "PT", "TT")},
                       d_min=float(closest[0]["dall"]), d_max=float(closest[-1]["dall"])),
        ham=ham,
    )


def learning_curve(ds: BlendDataset, draws: int = 200, seed: int = 0) -> Dict:
    """Median held-out errors for 6, 12 and 18 training pairs (stratified by pair type)."""
    groups = ["J", "LE-CT", "E_CT", "site"]
    types = {t: [k for k in ds.train if ds.pair_type(k) == t] for t in ("PP", "PT", "TT")}
    alloc = {6: (2, 2, 2), 12: (3, 5, 4), 18: (4, 7, 7)}
    allk = sorted(ds.blocks)
    desc = ds.descriptors()

    def mae(train, test):
        m = PairBlockModel(ds.species_order, 2).fit(desc, {k: ds.blocks[k] for k in train})
        err = m.test_errors(desc, {k: ds.blocks[k] for k in test})
        out = {g: [] for g in groups}
        for e, v in err.items():
            c = element_class(*e)
            if c in out:
                out[c] += np.abs(v).tolist()
        return {g: float(np.mean(v)) for g, v in out.items()}

    rng = np.random.default_rng(seed)
    res = {}
    for n, a in alloc.items():
        V = {g: [] for g in groups}
        for _ in range(draws):
            tr = [tuple(x) for t, m in zip(("PP", "PT", "TT"), a) for x in rng.choice(types[t], m, replace=False)]
            r = mae(tr, [k for k in allk if k not in tr])
            for g in groups:
                V[g].append(r[g])
        res[n] = {g: float(np.median(v)) for g, v in V.items()}
    res[24] = mae(ds.train, ds.blind)
    return res


def blend_windows(ham, tau: float = 0.5) -> Dict:
    """CT selection on the 882-state film Hamiltonian with pair-block and scalar floors."""
    H = ham.assemble()
    lam = np.linalg.eigvalsh(H)[:3]
    log = select_ct(H, range(ham.n_le_states), ham.ct_pair_blocks(), (0, 1, 2), tau=tau, per_step=5,
                    compare_scalar=True)
    for ent in log:
        lo, up, ls = np.array(ent["lower"]), np.array(ent["upper"]), np.array(ent["lower_scalar"])
        ent["true_error"] = float((up - lam).max())
        ent["contains"] = bool(np.all((lo <= lam + 1e-6) & (lam <= up + 1e-6)) and np.all(ls <= lam + 1e-6))
    return dict(exact=lam.tolist(), log=log)


def reproduce_blend(data_dir: Optional[str] = None, learning: bool = True, windows: bool = True) -> Dict:
    ds = load_blend(data_dir)
    out = dict(elements=element_accuracy(ds))
    fs = film_and_selection(ds)
    ham = fs.pop("ham")
    out["film"] = fs
    if learning:
        out["learning_curve"] = learning_curve(ds)
    if windows:
        out["windows"] = blend_windows(ham)
    return out


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Reproduce the CEPS blend numbers of the paper")
    p.add_argument("--data", default=None, help="blend data directory (default: data/blend or $CEPS_DATA)")
    p.add_argument("--quick", action="store_true", help="skip the learning curve and the windows")
    p.add_argument("--json", default=None, help="write all numbers to this JSON file")
    a = p.parse_args(argv)
    out = reproduce_blend(a.data, learning=not a.quick, windows=not a.quick)
    el, fi = out["elements"], out["film"]
    print("Pair-block model (LOO MAE / LOO max / blind MAE, meV):")
    for c in ("J", "LE-CT", "E_CT", "site", "intra", "CT-CT"):
        v = el["classes"][c]
        print(f"  {c:6s} {v['loo_mae']:6.1f} {v['loo_max']:6.1f} {v['blind_mae']:6.1f}   ({v['pct']:.2f}% of range)")
    print(f"  blind: MAE {el['blind_mae_all']:.1f} meV, {el['blind_inside'][0]}/{el['blind_inside'][1]} inside error bars")
    print(f"  CT model with distance only: LOO MAE {el['ct_distance_only_loo_mae']:.0f} meV")
    print("Film:", ", ".join(f"{s['E'] / 1000:.3f} eV ({100 * s['ct']:.0f}% CT, PR {s['pr']:.1f})" for s in fi["states"]))
    print(f"Certificate: bound {min(fi['bound_states']):.0f}-{max(fi['bound_states']):.0f} meV, 95% band {fi['band95']:.1f} meV")
    for k, v in fi["selection"].items():
        print(f"  {k:12s}", " ".join(f"{v['at'][n]:6.1f}" for n in (0, 20, 40, 80)), v.get("cross", ""))
    print(f"  n50 {fi['n50']}, n90 {fi['n90']}, top-20 types {fi['top20_types']}")
    if "learning_curve" in out:
        for n, v in out["learning_curve"].items():
            print(f"  learning curve n={n}:", {g: round(x, 1) for g, x in v.items()})
    if "windows" in out:
        for ent in out["windows"]["log"]:
            if ent["n_ct"] in (0, 100, 120, 140):
                print(f"  window n_CT={ent['n_ct']}: pair floor {ent['width']:.2f} meV, scalar floor "
                      f"{ent['width_scalar']:.1f} meV, true error {ent['true_error']:.2f} meV")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
