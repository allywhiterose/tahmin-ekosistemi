import pandas as pd

from tahmin import profile_ledger as pl
from tahmin import profiles


def test_leg_won_core_markets():
    assert pl.leg_won("1_1", None, "1", 2, 1) == 1
    assert pl.leg_won("1_1", None, "0", 1, 1) == 1
    assert pl.leg_won("1_1", None, "2", 1, 1) == 0
    assert pl.leg_won("2_92", None, "1 ve 0", 0, 0) == 1
    assert pl.leg_won("2_92", None, "0 ve 2", 2, 0) == 0
    assert pl.leg_won("2_101", 2.5, "Üst", 2, 1) == 1
    assert pl.leg_won("2_101", 2.5, "Alt", 2, 1) == 0
    assert pl.leg_won("2_89", None, "Var", 1, 0) == 0
    assert pl.leg_won("2_89", None, "Yok", 1, 0) == 1


def _res():
    legs = pd.DataFrame([
        {"league": "E0", "tarih": pd.Timestamp("2026-12-12"), "home": "Arsenal", "away": "Chelsea",
         "kickoff": "2026-12-12 15:00", "mkey": "1_1", "sov": None, "market": "Maç Sonucu", "secim": "1",
         "oran": 2.0, "blend_p": 0.5, "fair_p": 0.48},
        {"league": "E0", "tarih": pd.Timestamp("2026-12-12"), "home": "Everton", "away": "Leeds",
         "kickoff": "2026-12-12 15:00", "mkey": "2_101", "sov": 2.5, "market": "Alt/Üst", "secim": "Üst",
         "oran": 1.9, "blend_p": 0.52, "fair_p": 0.5}])
    return [{"n": 2, "legs": legs, "odds": 3.8, "p": 0.26, "ev": -0.012, "ev_piyasa": -0.09,
             "profil": profiles.PROFILE_BY_KEY["dengeli"]}, {"n": 0, "profil": profiles.PROFILE_BY_KEY["tek"]}]


def test_record_once_per_day_and_settle():
    led = pd.DataFrame(columns=pl.COLS)
    led, n = pl.record(led, _res(), "2026-12-12")
    assert n == 1 and len(led) == 2
    led2, n2 = pl.record(led, _res(), "2026-12-12")  # ikinci çalıştırma: değişiklik yok
    assert n2 == 0 and len(led2) == 2
    matches = pd.DataFrame([
        {"league": "E0", "date": pd.Timestamp("2026-12-12"), "home": "Arsenal", "away": "Chelsea", "hg": 2, "ag": 0},
        {"league": "E0", "date": pd.Timestamp("2026-12-12"), "home": "Everton", "away": "Leeds", "hg": 1, "ag": 1}])
    led3, done = pl.settle(led2, matches)
    assert done == 2
    c = pl.coupons(led3)
    assert len(c) == 1 and c.iloc[0]["result"] == 0  # Üst 2.5 tutmadı
    rep = pl.report(led3)
    row = rep[rep["profil"] == "Orta risk"].iloc[0]
    assert row["sonuclanan"] == 1 and row["tutan"] == 0 and row["roi"] == -1


def test_pending_coupon_has_no_result():
    led, _ = pl.record(pd.DataFrame(columns=pl.COLS), _res(), "2026-12-12")
    assert pd.isna(pl.coupons(led).iloc[0]["result"])
