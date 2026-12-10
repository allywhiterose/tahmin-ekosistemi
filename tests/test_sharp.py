import numpy as np
import pandas as pd

from tahmin import markets, profiles, sharp

NOW = pd.Timestamp("2026-12-10 10:00")
ROW = {"ps_h": 2.10, "ps_d": 3.50, "ps_a": 3.70, "ps_over": 1.95, "ps_under": 1.95,
       "avg_h": 2.05, "avg_d": 3.40, "avg_a": 3.60, "avg_over": 1.90, "avg_under": 1.90}


def test_fair_from_row_pinnacle_then_average():
    f = sharp.fair_from_row(ROW)
    assert f["src"] == "Pinnacle" and abs(f["h"] + f["d"] + f["a"] - 1) < 1e-9
    assert abs(f["over25"] - 0.5) < 1e-9
    f2 = sharp.fair_from_row({**ROW, "ps_h": np.nan})
    assert f2["src"] == "Ortalama"
    assert sharp.fair_from_row({k: np.nan for k in ROW}) is None


def test_direct_prob_markets():
    f = sharp.fair_from_row(ROW)
    assert sharp.direct_prob(f, "1_1", None, "1") == f["h"]
    assert abs(sharp.direct_prob(f, "2_92", None, "1 ve 0") - (f["h"] + f["d"])) < 1e-12
    assert sharp.direct_prob(f, "2_101", 2.5, "Alt") == 1 - f["over25"]
    assert sharp.direct_prob(f, "2_101", 3.5, "Alt") is None
    assert sharp.direct_prob(f, "2_89", None, "Var") is None


def test_add_sharp_direct_and_derived():
    t = pd.DataFrame([
        {"market": "Maç Sonucu", "secim": "1", "oran": 2.30, "mkey": "1_1", "sov": None},
        {"market": "Alt/Üst", "secim": "Üst", "oran": 1.80, "mkey": "2_101", "sov": 2.5},
        {"market": "Karşılıklı Gol", "secim": "Var", "oran": 1.80, "mkey": "2_89", "sov": None},
        {"market": "Korner", "secim": "Üst", "oran": 1.80, "mkey": "2_48", "sov": 9.5}])
    markets._add_sharp(t, ROW)
    assert list(t["sharp_tip"]) == ["doğrudan", "doğrudan", "türetilmiş", None]
    assert (t["sharp_src"].iloc[:3] == "Pinnacle").all()


def _scan(idd_home_odds):
    rows = []
    f = sharp.fair_from_row(ROW)
    for sec, o, sp in (("1", idd_home_odds, f["h"]), ("0", 3.1, f["d"]), ("2", 3.2, f["a"])):
        rows.append({"mac": "A - B", "tarih": pd.Timestamp("2026-12-10"), "league": "E0",
                     "kickoff": pd.Timestamp("2026-12-10 20:00"), "home": "A", "away": "B", "market": "Maç Sonucu",
                     "sov": None, "secim": sec, "oran": o, "model_p": np.nan, "guven": "orta", "mkey": "1_1",
                     "sharp_p": sp, "sharp_tip": "doğrudan", "sharp_src": "Pinnacle"})
    df = pd.DataFrame(rows)
    inv = 1 / df["oran"]
    df["fair_p"] = inv / inv.sum()
    return df


def test_pinnacle_value_detected_without_model():
    # iddaa ev sahibine 2.20 veriyor; Pinnacle adil oranı ~2.17 -> küçük gerçek değer
    sc = _scan(2.30)
    pool = profiles.leg_pool(sc, NOW)
    h = pool[pool["secim"] == "1"].iloc[0]
    assert h["kaynak"] == "Pinnacle" and h["blend_edge"] > 0
    v = profiles.sharp_values(sc, 0.02, NOW)
    assert list(v["secim"]) == ["1"] and v.iloc[0]["adil_oran"] < 2.30


def test_stale_pinnacle_is_dropped():
    sc = _scan(4.50)   # iddaa ev sahibine 4.50: Pinnacle %46 derken iddaa ~%22 -> eski oran / yanlış eşleşme
    pool = profiles.leg_pool(sc, NOW)
    assert "1" not in set(pool["secim"])


def test_betfair_exchange_used_when_no_pinnacle_and_thin_market_rejected():
    row = {**{k: np.nan for k in ROW}, "bfe_h": 2.20, "bfe_d": 3.60, "bfe_a": 3.80, "bfe_over": 2.02, "bfe_under": 2.00,
           "avg_h": 2.05, "avg_d": 3.40, "avg_a": 3.60}
    f = sharp.fair_from_row(row)
    assert f["src"] == "Betfair borsası" and f["over25"] is not None
    thin = {**row, "bfe_h": 1.90, "bfe_d": 3.00, "bfe_a": 3.20}   # toplam marj ~%17 -> likidite yok
    assert sharp.fair_from_row(thin)["src"] == "Ortalama"
