import pandas as pd

from tahmin import coupon


def _scan():
    rows = []

    def add(mac, mkey, market, sov, secim, oran, model_p, guven="orta", league="E0"):
        rows.append({"mac": mac, "tarih": pd.Timestamp("2026-12-12"), "league": league, "market": market,
                     "secim": secim, "oran": oran, "model_p": model_p, "guven": guven, "mkey": mkey, "sov": sov})
    # Maç A: Alt/Üst 2.5 -> model Üst'ü piyasadan çok yüksek görüyor
    add("A - B", "2_101", "Alt/Üst", "2.5", "Üst", 1.90, 0.62)
    add("A - B", "2_101", "Alt/Üst", "2.5", "Alt", 1.90, 0.38)
    # aynı maçta KG de var -> maç başına tek bacak
    add("A - B", "2_89", "Karşılıklı Gol", "", "Var", 1.80, 0.60)
    add("A - B", "2_89", "Karşılıklı Gol", "", "Yok", 1.95, 0.40)
    # Maç C: yarı marketi (düşük güven) -> asla önerilmez
    add("C - D", "2_60", "1.Yarı Alt/Üst", "1.5", "Üst", 2.60, 0.60, guven="düşük")
    add("C - D", "2_60", "1.Yarı Alt/Üst", "1.5", "Alt", 1.40, 0.40, guven="düşük")
    # 1X2 satırı yan market sayılmaz
    add("C - D", "1_1", "Maç Sonucu", "", "1", 3.00, 0.60)
    df = pd.DataFrame(rows)
    inv = 1 / df["oran"]
    df["fair_p"] = inv / inv.groupby([df["mac"], df["mkey"], df["sov"]]).transform("sum")
    df["blend_p"] = 0.5 * df["model_p"] + 0.5 * df["fair_p"]
    df["blend_edge"] = df["blend_p"] * df["oran"] - 1
    return df


def test_side_candidates_filters():
    c = coupon.side_candidates(_scan(), min_edge=0.04)
    assert not c.empty
    assert set(c["guven"]) == {"orta"}
    assert "1_1" not in set(c["mkey"])
    assert (c["blend_edge"] >= 0.04).all() and (c["blend_edge"] <= 0.25).all()


def test_mixed_one_leg_per_match_and_blend_shrinks():
    s = _scan()
    pred = pd.DataFrame()
    legs = coupon.mixed_candidates(pred, s)
    assert legs["mac"].is_unique
    # karışım ham model edge'inden küçüktür (piyasaya çekildi)
    r = s[(s["mkey"] == "2_101") & (s["secim"] == "Üst")].iloc[0]
    assert r["blend_edge"] < r["model_p"] * r["oran"] - 1


def test_no_candidates_no_coupon():
    c = coupon.build_mixed_coupon(pd.DataFrame(), pd.DataFrame())
    assert c["n"] == 0
    s = _scan(); s["blend_edge"] = -0.1
    assert coupon.build_mixed_coupon(pd.DataFrame(), s)["n"] == 0


def test_build_mixed_coupon_math():
    mc = coupon.build_mixed_coupon(pd.DataFrame(), _scan(), max_legs=3, min_edge=0.04)
    assert mc["n"] >= 1
    assert abs(mc["odds"] - mc["legs"]["oran"].prod()) < 1e-9
    assert abs(mc["ev"] - (mc["p"] * mc["odds"] - 1)) < 1e-9


def _pred(rows):
    base = {"model_kullanilan": "Stack", "bilinen_takim": True, "date": pd.Timestamp("2026-12-12"),
            "p_h": 0.4, "p_d": 0.3, "p_a": 0.3, "s_h": float("nan"), "s_d": float("nan"), "s_a": float("nan")}
    out = []
    for i, r in enumerate(rows):
        d = dict(base)
        d.update({"home": f"H{i}", "away": f"A{i}", "iddaa_pick": "H", "iddaa_odds": 2.5, "iddaa_edge": 0.10,
                  "p_h": 0.44, "league": "E0"})
        d.update(r)
        out.append(d)
    return pd.DataFrame(out)


def test_untested_leagues_need_higher_edge():
    p = _pred([{"league": "E0", "iddaa_edge": 0.05, "p_h": 0.42},
               {"league": "UEFA", "iddaa_edge": 0.05, "p_h": 0.42},   # %5 < %8 -> elenir
               {"league": "N1", "iddaa_edge": 0.07, "p_h": 0.43},     # ek lig, %7 < %8 -> elenir
               {"league": "N1", "iddaa_edge": 0.09, "p_h": 0.44}])
    c = coupon.candidate_legs(p, 0.03)
    assert sorted(c["league"]) == ["E0", "N1"] and c.loc[c["league"] == "N1", "iddaa_edge"].iloc[0] == 0.09


def test_min_prob_and_max_legs_and_odds_cap():
    p = _pred([{"iddaa_odds": 3.0, "iddaa_edge": 0.11, "p_h": 0.38},
               {"iddaa_odds": 3.0, "iddaa_edge": 0.10, "p_h": 0.37},
               {"iddaa_odds": 3.0, "iddaa_edge": 0.09, "p_h": 0.20}])  # p < %35 -> elenir
    c = coupon.build_coupon(p)
    assert c["n"] == 2                                   # varsayılan en fazla 2 bacak
    assert abs(c["odds"] - 9.0) < 1e-9
    p2 = _pred([{"iddaa_odds": 3.4, "iddaa_edge": 0.11, "p_h": 0.40},
                {"iddaa_odds": 3.4, "iddaa_edge": 0.10, "p_h": 0.39}])  # 3.4*3.4=11.56 > 10 -> tek bacak
    c2 = coupon.build_coupon(p2)
    assert c2["n"] == 1 and c2["odds"] == 3.4


def test_side_untested_league_needs_ten_percent():
    s = _scan()
    s["league"] = "N1"
    s.loc[:, "blend_edge"] = 0.08
    assert coupon.side_candidates(s).empty               # ek ligde %8 < %10
    s["league"] = "E0"
    assert not coupon.side_candidates(s).empty           # çekirdek ligde %8 >= %6


def test_edge_above_cap_is_rejected():
    p = _pred([{"iddaa_edge": 0.13, "p_h": 0.45}, {"iddaa_edge": 0.11, "p_h": 0.40}])
    c = coupon.candidate_legs(p, 0.03)
    assert len(c) == 1 and abs(c["iddaa_edge"].iloc[0] - 0.11) < 1e-9


def test_clamp_to_anchor_limits_gap_and_sums_to_one():
    import numpy as np
    from tahmin import market
    anchor = np.array([0.28, 0.30, 0.42])
    q = market.clamp_to_anchor([0.53, 0.20, 0.27], anchor)
    assert abs(q.sum() - 1) < 1e-12
    assert q[0] <= 0.28 + 0.05 + 0.03   # normalizasyon sonrası bile çapaya yakın kalır
