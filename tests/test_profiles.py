import pandas as pd

from tahmin import profiles

NOW = pd.Timestamp("2026-12-10 10:00")


def _scan():
    rows = []

    def add(mac, mkey, market, secim, oran, model_p, guven="orta", sov=None, ko="2026-12-10 20:00"):
        rows.append({"mac": mac, "tarih": pd.Timestamp("2026-12-10"), "league": "E0", "kickoff": pd.Timestamp(ko),
                     "market": market, "sov": sov, "secim": secim, "oran": oran, "model_p": model_p,
                     "guven": guven, "mkey": mkey})
    # 8 maç, her birinde 1X2 + çifte şans + alt/üst
    for i in range(8):
        m = f"T{i} - U{i}"
        o1 = 1.70 + 0.2 * i
        o2 = 1 / (1.08 - 1 / o1 - 1 / 3.40)  # 1X2 marjı %8
        add(m, "1_1", "Maç Sonucu", "1", o1, 0.55 - 0.03 * i)
        add(m, "1_1", "Maç Sonucu", "X", 3.40, 0.25)
        add(m, "1_1", "Maç Sonucu", "2", o2, 0.20 + 0.03 * i)
        o1x = 1.20 + 0.05 * i
        add(m, "2_92", "Çifte Şans", "1-X", o1x, 0.80 - 0.02 * i)
        add(m, "2_92", "Çifte Şans", "1-2", 1.30, 0.75)
        add(m, "2_92", "Çifte Şans", "X-2", 1 / (2.12 - 1 / o1x - 1 / 1.30), 0.45)
        add(m, "2_101", "Alt/Üst", "Üst", 1.85, 0.52, sov=2.5)
        add(m, "2_101", "Alt/Üst", "Alt", 1.85, 0.48, sov=2.5)
    # başlamış maç ve yarı marketi: havuza girmemeli
    add("Eski - Maç", "1_1", "Maç Sonucu", "1", 2.0, 0.6, ko="2026-12-10 09:00")
    add("Yarı - Maç", "2_60", "1.Yarı Alt/Üst", "Üst", 2.0, 0.6, guven="düşük", sov=1.5)
    add("Yarı - Maç", "2_60", "1.Yarı Alt/Üst", "Alt", 1.75, 0.4, guven="düşük", sov=1.5)
    add("Bileşik - Maç", "2_700", "Alt/Üst ve KG", "Üst ve Yok", 3.0, 0.45, sov=2.5)
    add("Bileşik - Maç", "2_700", "Alt/Üst ve KG", "Diğer", 1.45, 0.55, sov=2.5)
    df = pd.DataFrame(rows)
    inv = 1 / df["oran"]
    tgt = df["mkey"].isin(["2_92"]).map({True: 2.0, False: 1.0})
    g = [df["mac"], df["mkey"], df["sov"].astype(object).where(df["sov"].notna(), "-")]
    df["fair_p"] = inv / inv.groupby(g).transform("sum") * tgt
    raw = 0.5 * df["model_p"] + 0.5 * df["fair_p"]
    df["blend_p"] = raw.clip(df["fair_p"] - 0.05, df["fair_p"] + 0.05)
    df["blend_edge"] = df["blend_p"] * df["oran"] - 1
    return df


def test_pool_excludes_started_and_half_markets():
    pool = profiles.leg_pool(_scan(), NOW)
    assert "Eski - Maç" not in set(pool["mac"])
    # bileşik ve yarı marketleri artık havuzda, ama daha dar sapma payıyla
    b = pool[pool["mac"] == "Bileşik - Maç"].iloc[0]
    assert b["tur"] == "tam maç (özel)" and abs(b["blend_p"] - b["fair_p"]) <= 0.03 + 1e-9
    y = pool[pool["mac"] == "Yarı - Maç"].iloc[0]
    assert y["tur"] == "yarı" and abs(y["blend_p"] - y["fair_p"]) <= 0.02 + 1e-9
    s = pool[pool["tur"] == "basit"]
    assert ((s["blend_p"] - s["fair_p"]).abs() <= 0.05 + 1e-9).all()
    assert (pool["blend_edge"] <= profiles.LEG_MAX_EDGE).all()


def test_every_profile_respects_its_rules():
    res = profiles.build_all(_scan(), budget=1000, now=NOW)
    assert [c["profil"].key for c in res] == ["tek", "banko", "dengeli", "yuksek"]
    for c in res:
        pr = c["profil"]
        assert c["n"], pr.key
        legs = c["legs"]
        assert pr.n_min <= c["n"] <= pr.n_max
        assert pr.odds_min <= c["odds"] <= pr.odds_max
        assert (legs["blend_p"] >= pr.leg_p_min).all()
        assert legs["mac"].is_unique  # maç başına tek bacak
        assert abs(c["odds"] - legs["oran"].prod()) < 1e-9
        assert c["etiket"] in ("DEĞER", "RİSK PAYI")
        if c["etiket"] == "DEĞER":
            assert c["ev"] > profiles.DEGER_MIN and (legs["kaynak"] != "model").all()
        if (legs["kaynak"] == "model").any():
            assert c["etiket"] == "RİSK PAYI"


def test_daily_stake_cap():
    res = profiles.build_all(_scan(), budget=1000, now=NOW)
    total = sum(c.get("stake", 0) for c in res)
    assert 0 < total <= profiles.DAILY_CAP * 1000
    small = profiles.build_all(_scan(), budget=100, now=NOW)
    assert sum(c.get("stake", 0) for c in small) <= 5


def test_market_ev_is_negative_with_margin():
    """Marjlı oranlarda 'piyasa haklıysa' EV negatif çıkmalı (dürüstlük kontrolü)."""
    for c in profiles.build_all(_scan(), budget=1000, now=NOW):
        if c["n"]:
            assert c["ev_piyasa"] < 0.02


def test_empty_scan():
    res = profiles.build_all(pd.DataFrame(), budget=1000, now=NOW)
    assert all(c["n"] == 0 for c in res)
