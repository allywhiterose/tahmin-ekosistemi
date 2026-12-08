import numpy as np
import pandas as pd

from tahmin import iddaa, markets
from tahmin.model import DixonColes
from scipy.stats import poisson
from datetime import datetime, timezone, timedelta

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


def grid(lam=1.6, mu=1.1, n=10):
    g = np.arange(n + 1)
    return np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))


def test_every_market_sums_to_one():
    P = grid(); P = P / P.sum()
    probs = markets.price_event(P, 1.6, 1.1)
    groups = {}
    for (mk, sov, name), (p, conf) in probs.items():
        assert 0 <= p <= 1 + 1e-9, (mk, sov, name, p)
        groups.setdefault((mk, sov), 0.0)
        groups[(mk, sov)] += p
    for k, s in groups.items():
        want = 2.0 if k[0] in ("2_92", "2_77") else 1.0   # çifte şans: her biri iki sonucu kapsar
        assert abs(s - want) < 1e-6, (k, s)
    assert len(groups) > 60


def test_known_values():
    P = grid(); P = P / P.sum()
    pr = markets.price_event(P, 1.6, 1.1)
    p_over25 = pr[("2_101", 2.5, "Üst")][0]
    i, j = np.indices(P.shape)
    assert abs(p_over25 - P[(i + j) > 2.5].sum()) < 1e-12
    assert pr[("1_1", None, "1")][0] > pr[("1_1", None, "2")][0]       # güçlü ev
    # -1 handikapta ev kazanma olasılığı düz 1'den küçük
    assert pr[("2_100", -1.0, "1")][0] < pr[("1_1", None, "1")][0]


def test_parse_all_markets_and_price_table():
    cfg = {"data": {"m": {"1_1": {"n": "Maç Sonucu"}, "2_101": {"n": "Alt/Üst {0}"},
                          "2_89": {"n": "Karşılıklı Gol"}, "2_48": {"n": "Toplam Korner Sayısı Alt/Üst {0}"}}}}
    ev = {"i": 7, "hn": "A", "an": "B", "d": int((NOW + timedelta(hours=5)).timestamp() * 1000), "ci": 1, "m": [
        {"t": 1, "st": 1, "o": [{"n": "1", "odd": 1.9}, {"n": "0", "odd": 3.6}, {"n": "2", "odd": 3.9}]},
        {"t": 2, "st": 101, "sov": 2.5, "o": [{"n": "Alt", "odd": 2.1}, {"n": "Üst", "odd": 1.75}]},
        {"t": 2, "st": 89, "o": [{"n": "Var", "odd": 1.8}, {"n": "Yok", "odd": 1.95}]},
        {"t": 2, "st": 48, "sov": 9.5, "o": [{"n": "Alt", "odd": 1.8}, {"n": "Üst", "odd": 1.8}]},
        {"t": 2, "st": 999, "o": [{"n": "X", "odd": 2.0}]}]}
    snap = iddaa.parse_events({"data": {"events": [ev]}}, cfg, None, NOW)
    mk = snap.markets
    assert set(mk["mkey"]) == {"1_1", "2_101", "2_89", "2_48"}      # bilinmeyen/bozuk grup atıldı
    P = grid(); P = P / P.sum()
    t = markets.price_table(mk, 7, P, 1.6, 1.1)
    assert t.loc[t["mkey"] == "2_48", "guven"].iloc[0] == "model yok"   # korner modellenmiyor
    row = t[(t["mkey"] == "2_101") & (t["secim"] == "Üst")].iloc[0]
    assert abs(row["edge"] - (row["model_p"] * 1.75 - 1)) < 1e-12
