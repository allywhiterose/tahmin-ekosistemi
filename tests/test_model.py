import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from tahmin import market, synth
from tahmin.model import DixonColes


@pytest.fixture(scope="module")
def league():
    matches, fx, truth, names = synth.generate(n_seasons=3, seed=1, return_truth=True)
    return matches, truth, names


def test_gradient_matches_numeric(league):
    matches, _, _ = league
    df = matches.iloc[:400]
    m = DixonColes()
    teams = sorted(set(df.home) | set(df.away))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h = df.home.map(idx).to_numpy()
    a = df.away.map(idx).to_numpy()
    x = df.hg.to_numpy(int)
    y = df.ag.to_numpy(int)
    w = np.random.default_rng(0).uniform(0.3, 1, len(df))
    rng = np.random.default_rng(2)
    p = rng.normal(0, 0.1, 3 + 2 * n)
    p[2] = 0.05
    f = lambda q: m._objective(q, h, a, x, y, w, n)[0]
    g = lambda q: m._objective(q, h, a, x, y, w, n)[1]
    assert check_grad(f, g, p) / np.linalg.norm(g(p)) < 1e-5


def test_recovers_team_strength(league):
    matches, truth, names = league
    last = matches.season.iloc[-1]
    model = DixonColes(half_life_days=500).fit(matches)
    att_true, dfn_true = truth[last]
    est = model.ratings().set_index("takim").loc[names]
    true_overall = att_true + dfn_true
    corr = np.corrcoef(est["genel"].to_numpy(), true_overall)[0, 1]
    assert corr > 0.8, corr


def test_probabilities_sum_to_one(league):
    matches, _, names = league
    model = DixonColes().fit(matches)
    p = model.predict(names[0], names[1])
    assert abs(p["p_h"] + p["p_d"] + p["p_a"] - 1) < 1e-9
    assert 0 < p["p_over25"] < 1 and 0 < p["p_btts"] < 1
    # bilinmeyen takım hata vermemeli
    model.predict("Yeni Takim", names[0])


def test_devig_sums_to_one():
    odds = np.array([[2.0, 3.4, 4.0], [1.5, 4.2, 7.0]])
    for method in ("proportional", "power"):
        q = market.devig(odds, method)
        assert np.allclose(q.sum(axis=1), 1.0)
    # power yöntemi favori-uzun şans yanlılığında favoriye daha fazla olasılık verir
    assert market.devig(odds, "power")[1, 0] > market.devig(odds, "proportional")[1, 0]


def test_kelly_zero_without_edge():
    assert market.kelly_fraction(0.4, 2.0) == 0
    assert market.kelly_fraction(0.6, 2.0) > 0


def test_warm_start_matches_cold_start(league):
    matches, _, names = league
    a = matches[matches.date < matches.date.min() + pd.Timedelta(days=500)]
    b = matches[matches.date < matches.date.min() + pd.Timedelta(days=540)]
    prev = DixonColes().fit(a)
    cold = DixonColes().fit(b)
    warm = DixonColes().fit(b, init=prev)
    for h, aw in [(names[0], names[1]), (names[2], names[3])]:
        pc, pw = cold.predict(h, aw), warm.predict(h, aw)
        assert abs(pc["p_h"] - pw["p_h"]) < 0.004 and abs(pc["p_a"] - pw["p_a"]) < 0.004
