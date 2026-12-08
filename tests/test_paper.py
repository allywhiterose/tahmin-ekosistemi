from datetime import datetime, timezone

import pandas as pd

from tahmin import paper

NOW = datetime(2026, 12, 7, 12, 0)  # naive = UTC


def pred_row(home, away, day, p, odds, start_h=20, edge=None, value=True, model="Stack"):
    pick = max(range(3), key=lambda i: p[i] * odds[i])
    e = p[pick] * odds[pick] - 1
    return {"league": "E0", "date": pd.Timestamp(day), "home": home, "away": away,
            "p_h": p[0], "p_d": p[1], "p_a": p[2], "s_h": p[0], "s_d": p[1], "s_a": p[2],
            "model_kullanilan": model, "bilinen_takim": True,
            "m_h": 0.45, "m_d": 0.27, "m_a": 0.28,
            "iddaa_h": odds[0], "iddaa_d": odds[1], "iddaa_a": odds[2],
            "iddaa_start_utc": pd.Timestamp(f"{day} {start_h:02d}:00"),
            "iddaa_pick": "HDA"[pick], "iddaa_odds": odds[pick], "iddaa_edge": e, "iddaa_value": e >= 0.03}


def led0():
    return pd.DataFrame(columns=paper.COLS)


def test_record_coupon_lock_settle_report():
    pred = pd.DataFrame([pred_row("A", "B", "2026-12-08", (0.60, 0.22, 0.18), (1.85, 3.4, 4.0)),
                         pd.Series(pred_row("C", "D", "2026-12-08", (0.55, 0.25, 0.20), (2.00, 3.3, 4.2)))])
    led = paper.record(led0(), pred, NOW)
    assert len(led) == 2 and led["value"].all()
    led, c = paper.make_daily_coupon(led, pred, "2026-12-07", 3, 0.03, NOW)
    assert c is not None and c["n"] == 2
    assert (led["coupon_id"] == "2026-12-07").all()
    # ikinci kez kupon kurulmaz
    led2, c2 = paper.make_daily_coupon(led, pred, "2026-12-07", 3, 0.03, NOW)
    assert c2 is None
    # kilitli bacak yeni oranla ezilmez
    changed = pred.copy()
    changed["iddaa_odds"] = 1.5
    led3 = paper.record(led, changed, NOW)
    assert list(led3["pick_odds"].astype(float)) == [1.85, 2.0]
    # sonuçlandırma
    matches = pd.DataFrame({"league": ["E0", "E0"], "date": pd.to_datetime(["2026-12-08"] * 2),
                            "home": ["A", "C"], "away": ["B", "D"], "res": ["H", "D"],
                            "close_h": [2.0, 2.0], "close_d": [3.5, 3.5], "close_a": [4.0, 4.0]})
    led4 = paper.settle(led, matches)
    assert list(led4["result"]) == ["H", "D"]
    rep = paper.report(led4)
    assert rep["n_settled"] == 2 and rep["value"]["n"] == 2
    assert rep["coupon_stats"]["n_done"] == 1 and rep["coupon_stats"]["won"] == 0  # 2. bacak tutmadı
    assert "ll_diff" in rep
    assert "Kuponlar" in paper.format_report(rep)


def test_no_record_after_kickoff_and_settled_untouched():
    p = pd.DataFrame([pred_row("A", "B", "2026-12-07", (0.6, 0.2, 0.2), (2.1, 3.4, 4.0), start_h=10)])
    assert paper.record(led0(), p, NOW).empty  # 10:00'da başlamış, şimdi 12:00


def test_local_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "LEDGER_PATH", tmp_path / "l.csv")
    monkeypatch.delenv("LEDGER_GH_TOKEN", raising=False)
    pred = pd.DataFrame([pred_row("A", "B", "2026-12-08", (0.6, 0.2, 0.2), (2.1, 3.4, 4.0))])
    paper.save_ledger(paper.record(paper.load_ledger(), pred, NOW))
    assert len(paper.load_ledger()) == 1 and not paper._state["persistent"]


def test_settle_after_csv_roundtrip_with_empty_result(tmp_path, monkeypatch):
    """Sonuçsuz defter CSV'den okununca 'result' float64 olur; settle yine de 'H/D/A' yazabilmeli."""
    monkeypatch.setattr(paper, "LEDGER_PATH", tmp_path / "l.csv")
    monkeypatch.delenv("LEDGER_GH_TOKEN", raising=False)
    pred = pd.DataFrame([pred_row("A", "B", "2026-12-08", (0.6, 0.2, 0.2), (2.1, 3.4, 4.0))])
    paper.save_ledger(paper.record(paper.load_ledger(), pred, NOW))
    led = paper.load_ledger()
    matches = pd.DataFrame({"league": ["E0"], "date": pd.to_datetime(["2026-12-08"]),
                            "home": ["A"], "away": ["B"], "res": ["H"]})
    assert list(paper.settle(led, matches)["result"]) == ["H"]


def test_bankroll_sim_and_gap_table():
    v = pd.DataFrame({"date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]),
                      "key": list("abcd"), "pick": ["H", "H", "D", "A"], "result": ["H", "A", "D", "A"],
                      "pick_odds": [2.0, 2.0, 3.0, 2.5], "pick_p": [0.55, 0.55, 0.38, 0.45],
                      "m_h": [0.45, 0.45, 0.28, 0.30], "m_d": [0.27, 0.27, 0.30, 0.30], "m_a": [0.28, 0.28, 0.42, 0.40]})
    sim = paper.bankroll_sim(v)
    assert set(sim) == {"sabit %1", "sabit %2", "çeyrek-Kelly"}
    assert sim["sabit %1"]["son_kasa"] > 0 and 0 <= sim["sabit %1"]["max_dusus"] < 0.05
    g = paper.gap_table(v)
    assert g["n"].sum() == 4 and set(g["fark"].astype(str)) <= {"<2 puan", "2-5 puan", ">5 puan"}
