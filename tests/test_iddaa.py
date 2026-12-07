from datetime import datetime, timedelta, timezone

import pandas as pd

from tahmin import iddaa
from tahmin.names import canon, name_score

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
T = lambda h: int((NOW + timedelta(hours=h)).timestamp() * 1000)  # noqa: E731

CONFIG = {"data": {"m": {"1_1": {"n": "Maç Sonucu"}, "2_1": {"n": "Çifte Şans"}}}}


def ev(i, hn, an, h, odds, comp=1):
    return {"i": i, "hn": hn, "an": an, "d": T(h), "ci": comp,
            "m": [{"t": 1, "st": 1, "o": [{"n": "1", "odd": odds[0]}, {"n": "0", "odd": odds[1]},
                                           {"n": "2", "odd": odds[2]}]},
                  {"t": 2, "st": 1, "o": [{"n": "1-0", "odd": 1.2}]}]}


PAYLOAD = {"data": {"events": [
    ev(1, "Galatasaray", "Fenerbahçe", 5, (2.10, 3.40, 3.30)),
    ev(2, "Manchester United", "Arsenal", 30, (3.10, 3.50, 2.20)),
    ev(3, "Bozuk FC", "Hatalı SK", 6, (1.05, 1.05, 1.05)),        # marj çok düşük/yüksek -> red
    ev(4, "Geçmiş", "Maç", -2, (2.0, 3.0, 3.0)),                  # başlamış -> atla
    ev(5, "Aralık", "Dışı", 7, (0.5, 3.0, 3.0)),                  # oran < 1.01 -> red
]}}


def test_parse_and_validate():
    snap = iddaa.parse_events(PAYLOAD, CONFIG, None, NOW)
    assert snap.n_events == 5
    assert list(snap.events["home"]) == ["Galatasaray", "Manchester United"]
    assert snap.n_rejected == 2
    assert 1.0 < snap.events["iddaa_margin"].max() < 1.5


def test_no_market_config_gives_no_odds():
    snap = iddaa.parse_events(PAYLOAD, {"data": {"m": {}}}, None, NOW)
    assert snap.events.empty and any("market kodu" in n for n in snap.notes)


def test_name_matching():
    assert canon("Manchester United") == canon("Man United") == "man united"
    assert name_score("Galatasaray", "Galatasaray SK") == 1.0
    assert name_score("Fenerbahce", "Fenerbahçe") == 1.0
    assert name_score("Dortmund", "Borussia Dortmund") == 1.0
    assert name_score("Arsenal", "Chelsea") < 0.8
    assert name_score("Ath Madrid", "Atletico Madrid") == 1.0


def test_match_fixtures_one_to_one():
    snap = iddaa.parse_events(PAYLOAD, CONFIG, None, NOW)
    fx = pd.DataFrame({"league": ["T1", "E0", "E0"],
                       "date": [pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-08"), pd.Timestamp("2026-12-08")],
                       "home": ["Galatasaray", "Man United", "Chelsea"],
                       "away": ["Fenerbahce", "Arsenal", "Everton"]})
    m = iddaa.match_fixtures(fx, snap)
    assert m.loc[0, "iddaa_h"] == 2.10 and m.loc[1, "iddaa_a"] == 2.20
    assert pd.isna(m.loc[2, "iddaa_h"])


def test_match_rejects_wrong_day():
    snap = iddaa.parse_events(PAYLOAD, CONFIG, None, NOW)
    fx = pd.DataFrame({"league": ["T1"], "date": [pd.Timestamp("2026-12-20")],
                       "home": ["Galatasaray"], "away": ["Fenerbahce"]})
    assert pd.isna(iddaa.match_fixtures(fx, snap).loc[0, "iddaa_h"])


def test_attach_value_uses_iddaa_odds():
    snap = iddaa.parse_events(PAYLOAD, CONFIG, None, NOW)
    pred = pd.DataFrame({"league": ["T1"], "date": [pd.Timestamp("2026-12-07")], "home": ["Galatasaray"],
                         "away": ["Fenerbahce"], "p_h": [0.60], "p_d": [0.22], "p_a": [0.18],
                         "model_kullanilan": ["Dixon-Coles"]})
    r = iddaa.attach_iddaa(pred, snap, min_edge=0.03).iloc[0]
    assert r["iddaa_pick"] == "H" and abs(r["iddaa_edge"] - (0.60 * 2.10 - 1)) < 1e-9 and r["iddaa_value"]


def test_coupon_filters_and_math():
    from tahmin import coupon
    snap = iddaa.parse_events(PAYLOAD, CONFIG, None, NOW)
    pred = pd.DataFrame({"league": ["T1", "E0"],
                         "date": [pd.Timestamp("2026-12-07"), pd.Timestamp("2026-12-08")],
                         "home": ["Galatasaray", "Man United"], "away": ["Fenerbahce", "Arsenal"],
                         "p_h": [0.60, 0.40], "p_d": [0.22, 0.25], "p_a": [0.18, 0.35],
                         "model_kullanilan": ["Dixon-Coles"] * 2, "bilinen_takim": [True, True]})
    a = iddaa.attach_iddaa(pred, snap)
    c = coupon.build_coupon(a, max_legs=3, min_edge=0.03, max_edge=0.30)
    assert c["n"] >= 1 and abs(c["odds"] - c["legs"]["iddaa_odds"].prod()) < 1e-9
    assert abs(c["ev"] - (c["p"] * c["odds"] - 1)) < 1e-9
    assert coupon.build_coupon(a, min_edge=0.5)["n"] == 0
