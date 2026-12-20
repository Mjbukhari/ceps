"""The pentacene:tetracene blend numbers of the paper, reproduced from the raw TDDFT blocks.

Values are compared at the precision printed in the manuscript (CEPS_manuscript.tex).
"""
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.pyscf]


def r(x, n=1):
    return round(x + 0.0, n)


def test_element_table(blend_results):
    c = blend_results["elements"]["classes"]
    # Table 2: LOO MAE / LOO max / blind MAE (meV)
    assert (r(c["J"]["loo_mae"]), r(c["J"]["blind_mae"])) == (2.0, 1.4)
    # the largest LOO error of J is 9.648 meV (the manuscript prints 9.7)
    assert r(c["J"]["loo_max"], 3) == 9.648
    assert (r(c["LE-CT"]["loo_mae"]), r(c["LE-CT"]["loo_max"]), r(c["LE-CT"]["blind_mae"])) == (1.7, 20.1, 1.1)
    assert (r(c["E_CT"]["loo_mae"]), r(c["E_CT"]["loo_max"]), r(c["E_CT"]["blind_mae"])) == (12.2, 53.9, 11.1)
    assert (r(c["site"]["loo_mae"]), r(c["site"]["loo_max"]), r(c["site"]["blind_mae"])) == (4.5, 30.0, 2.5)
    assert (r(c["intra"]["loo_mae"]), r(c["CT-CT"]["loo_mae"])) == (0.5, 2.7)
    assert (r(c["intra"]["loo_max"]), r(c["CT-CT"]["loo_max"])) == (2.0, 6.4)
    assert (r(c["intra"]["blind_mae"]), r(c["CT-CT"]["blind_mae"])) == (0.4, 2.4)
    assert [round(x) for x in c["J"]["range"]] == [-40, 30]
    assert [round(x) for x in c["E_CT"]["range"]] == [2513, 4381]
    assert [round(x) for x in c["site"]["range"]] == [2584, 4017]
    # 0.3 to 2.8 % of the range
    assert r(min(c[k]["pct"] for k in ("J", "LE-CT", "E_CT", "site"))) == 0.3
    assert r(max(c[k]["pct"] for k in ("J", "LE-CT", "E_CT", "site"))) == 2.8


def test_blind_pairs_and_ct_model(blend_results):
    e = blend_results["elements"]
    assert r(e["blind_mae_all"]) == 2.4
    assert e["blind_inside"] == [63, 63]
    mp = e["mixed_pair"]
    assert mp["pair"] == [97, 98]
    assert [round(x) for x in mp["lect_range"]] == [159, 200]
    assert mp["lect_maxerr"] < 3.0
    assert round(e["ct_distance_only_loo_mae"]) == 304


def test_gauge(blend_results):
    g = blend_results["elements"]["gauge"]
    assert (g["lect_above_1meV"], g["lect_above_1meV_same"]) == (154, 154)
    assert (g["lect_total"], g["lect_same_sign"]) == (216, 215)
    assert (g["J_sign_matches_Jc"], g["n_pairs"]) == (27, 27)
    assert round(g["min_abs_J"]) == 20


def test_film_states(blend_results):
    s = blend_results["film"]["states"]
    assert [round(x["E"] / 1000, 3) for x in s] == [1.863, 1.878, 1.910]
    assert sorted(round(100 * x["ct"]) for x in s) == [40, 40, 41]
    assert [round(x["pr"]) for x in s] == [10, 10, 14]
    assert all(x["pentacene_in_top15"] == 15 for x in s)


def test_certificate_and_selection_table(blend_results):
    f = blend_results["film"]
    assert f["n_predicted"] == 314
    assert (round(min(f["bound_states"])), round(max(f["bound_states"]))) == (146, 156)
    assert r(f["band95"]) == 9.9
    sel = f["selection"]
    assert [round(sel["certificate"]["at"][n]) for n in (0, 20, 40, 80)] == [156, 92, 65, 24]
    assert [round(sel["com"]["at"][n]) for n in (0, 20, 40, 80)] == [156, 137, 126, 104]
    assert [round(sel["atom"]["at"][n]) for n in (0, 20, 40, 80)] == [156, 154, 152, 129]
    assert [round(sel["random"]["at"][n]) for n in (0, 20, 40, 80)] == [156, 149, 140, 123]
    assert (sel["certificate"]["cross"][100], sel["certificate"]["cross"][60], sel["certificate"]["cross"][40]) == (17, 42, 59)
    assert sel["com"]["cross"][100] == 82 and sel["com"]["cross"][40] > 80
    assert sel["atom"]["cross"][100] > 80
    assert r(sel["certificate"]["band40"]) == 4.3
    assert (r(sel["com"]["band40"]), r(max(sel["atom"]["band40"], sel["random"]["band40"]))) == (8.5, 9.7)
    assert f["n50"] == 25
    assert f["n90"] == dict(certificate=79, com=265, atom=265)
    lr = f["long_range"]
    assert lr["n_site_pairs"] == 4609 and lr["n_above_5meV"] == 519
    assert round(lr["max_abs"]) == 26
    assert [round(x) for x in lr["shift"]] == [-21, -24, -14]
    assert f["top20_types"]["PP"] == 20
    assert f["closest20"]["types"] == dict(PP=1, PT=19, TT=0)
    assert (r(f["closest20"]["d_min"], 2), r(f["closest20"]["d_max"], 2)) == (2.26, 2.33)


def test_learning_curve(blend_results):
    lc = blend_results["learning_curve"]
    assert [r(lc[12][g]) for g in ("J", "LE-CT", "E_CT", "site")] == [1.9, 1.7, 12.9, 4.7]
    assert [r(lc[18][g]) for g in ("J", "LE-CT", "E_CT", "site")] == [1.8, 1.3, 11.7, 3.8]
    assert [r(lc[24][g]) for g in ("J", "LE-CT", "E_CT", "site")] == [1.4, 1.1, 11.1, 2.5]


def test_blend_windows(blend_results):
    w = blend_results["windows"]
    log = {e["n_ct"]: e for e in w["log"]}
    assert all(e["contains"] for e in w["log"])
    assert round(log[0]["true_error"]) == 486
    assert [r(log[n]["width"], 2) for n in (100, 120, 140)] == [21.40, 4.17, 0.82]
    for n in (100, 120, 140):
        assert abs(log[n]["width"] - log[n]["true_error"]) < 1e-6      # pair floor exact
    assert [round(log[n]["width_scalar"]) for n in (100, 120, 140)] == [104, 62, 55]
