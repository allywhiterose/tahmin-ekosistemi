import numpy as np
import pandas as pd
import pytest

from tahmin import synth
from tahmin.backtest import evaluate, run_backtest, simulate_bets
from tahmin.features import FEATURES, KEYS, build_features
from tahmin.stacking import MarketStacker


@pytest.fixture(scope="module")
def matches():
    m, _ = synth.generate("E0", n_seasons=3, seed=3, open_noise=0.0)
    return m.sort_values("date").reset_index(drop=True)


def test_features_have_no_lookahead(matches):
    """Bir maçın özellikleri, o maçtan SONRAKİ hiçbir sonuca bağlı olmamalı."""
    base = build_features(matches)
    i = 300
    changed = matches.copy()
    # i. maçtan sonraki tüm maçların sonuçlarını/şutlarını boz
    later = changed.index > i
    for c in ["hg", "ag", "h_sot", "a_sot", "h_shots", "a_shots"]:
        changed.loc[later, c] = changed.loc[later, c] + 7
    alt = build_features(changed)
    cols = [c for c in FEATURES if c != "f_rest_diff"]
    pd.testing.assert_frame_equal(base.loc[:i, cols], alt.loc[:i, cols])


def test_rest_days(matches):
    F = build_features(matches)
    assert F["f_rest_diff"].between(-7, 7).all()
    # haftalık fikstür: kısa dinlenme bayrağı sentetikte hemen hiç olmamalı
    assert F["f_rest_h_short"].mean() < 0.05


def test_first_matches_have_nan_form(matches):
    F = build_features(matches)
    assert F.loc[:5, "f_sot"].isna().all()  # ilk maçlarda geçmiş yok -> NaN (sızıntı yok)


def test_stacker_stays_near_market_when_market_is_fair():
    """Piyasa adilken (özellikler gürültü) düzeltme modeli piyasadan belirgin sapmamalı."""
    m, _ = synth.generate("E0", n_seasons=4, seed=5, open_noise=0.0)
    bt = run_backtest(m, ["E0"], test_seasons=2, log=lambda *_: None)
    table, stats = evaluate(bt)
    assert "stack" in stats
    # tek ligde küçük örneklem (~760 maç): küçük bir ezberleme maliyeti normal, ama sınırlı kalmalı.
    # (Birden çok ligle havuzlanınca maliyet ~0.001-0.002'ye iner.)
    assert abs(stats["stack"]["ll_diff"]) < 0.01
    ll = dict(zip(table["yontem"], table["logloss"]))
    assert ll["Stack (piyasa+düzeltme)"] < ll["Naive (frekans)"]


def test_clv_requires_same_bookmaker():
    m, _ = synth.generate("E0", n_seasons=4, seed=6, open_noise=0.1)
    bt = run_backtest(m, ["E0"], test_seasons=2, log=lambda *_: None)
    _, s = simulate_bets(bt, min_edge=0.03)
    assert s["n_clv"] == s["n_bets"] and s["avg_clv"] > 0  # hatalı açılış oranı -> pozitif CLV
    bt2 = bt.copy()
    bt2["book_close"] = "B365C"  # farklı bahisçi -> CLV hesaplanmamalı
    _, s2 = simulate_bets(bt2, min_edge=0.03)
    assert s2["n_clv"] == 0 and np.isnan(s2["avg_clv"])


def test_ridge_shrinks_to_market():
    m, _ = synth.generate("E0", n_seasons=4, seed=7, open_noise=0.1)
    bt = run_backtest(m, ["E0"], test_seasons=2, stack=True, log=lambda *_: None)
    d = bt.dropna(subset=["p_h"]).copy()
    for c in FEATURES:
        d[c] = d[c].fillna(0)
    weak = MarketStacker(ridge=1e6).fit(d)
    assert np.abs(weak.B).max() < 1e-3
