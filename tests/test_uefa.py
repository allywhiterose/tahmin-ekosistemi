import pandas as pd

from tahmin import data, uefa

SAMPLE = """= UEFA Champions League 2025/26

▪ League, Matchday 1
  Tue Sep 16 2025
    18:45  Athletic Club (ESP)     v Arsenal FC (ENG)         0-2 (0-0)
           Sport Lisboa e Benfica (POR) v Qarabağ Ağdam FK (AZE)   2-3 (2-1)
  Wed Sep 17
    21:00  AFC Ajax (NED)          v FC Internazionale Milano (ITA)  0-2 (0-1)

▪ Knockout, Round of 16
  Tue Feb 17 2026
    21:00  FC Bayern München (GER) v Real Madrid CF (ESP)  1-1 (0-0)

▪ Finals, Final
  Sat May 30
    18:00  Paris Saint-Germain FC (FRA) v Arsenal FC (ENG)         4-3 pen. 1-1 a.e.t. (1-1, 0-1)
"""


def test_parse_openfootball():
    d = uefa.parse_openfootball(SAMPLE, 2025)
    assert len(d) == 5
    assert list(d["home"][:2]) == ["Athletic Club", "Sport Lisboa e Benfica"]
    assert d.loc[2, "date"] == pd.Timestamp("2025-09-17")
    assert d.loc[3, "date"] == pd.Timestamp("2026-02-17")  # yıl atlaması
    assert list(d["res"]) == ["A", "A", "A", "D", "D"]
    last = d.iloc[-1]
    assert (last["hg"], last["ag"], last["date"]) == (1.0, 1.0, pd.Timestamp("2026-05-30"))  # penaltı skoru değil
    assert (d["league"] == "CL").all() and (d["season"] == "2526").all()


def test_parse_api():
    payload = {"matches": [
        {"utcDate": "2026-12-09T20:00:00Z", "status": "FINISHED", "homeTeam": {"name": "Arsenal FC"},
         "awayTeam": {"name": "Club Brugge KV"}, "score": {"fullTime": {"home": 3, "away": 0}}},
        {"utcDate": "2026-12-10T20:00:00Z", "status": "TIMED", "homeTeam": {"name": "FC Barcelona"},
         "awayTeam": {"name": "Paris Saint-Germain FC"}, "score": {"fullTime": {"home": None, "away": None}}},
        {"utcDate": "2027-03-10T20:00:00Z", "status": "SCHEDULED", "homeTeam": {"name": None},
         "awayTeam": {"name": None}, "score": {}},
        {"utcDate": "2026-12-09T20:00:00Z", "status": "FINISHED", "homeTeam": {"name": "A"},
         "awayTeam": {"name": "B"}, "score": {"fullTime": {"home": 4, "away": 3}, "regularTime": {"home": 1, "away": 1}}},
    ]}
    played, up = uefa.parse_api(payload)
    assert len(played) == 2 and len(up) == 1
    assert played.iloc[0]["res"] == "H" and played.iloc[0]["season"] == "2627"
    assert played.iloc[1]["res"] == "D"  # regularTime tercih edilir
    assert up.iloc[0]["home"] == "FC Barcelona" and pd.isna(up.iloc[0]["hg"])


def test_update_cl_saves_results_not_fixtures(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    hist = uefa.parse_openfootball(SAMPLE, 2025)
    fx = uefa._frame([{"league": "CL", "season": "fixture", "date": pd.Timestamp("2026-12-10"),
                       "home": "FC Barcelona", "away": "Paris Saint-Germain FC",
                       "hg": float("nan"), "ag": float("nan")}])
    monkeypatch.setattr(uefa, "fetch_history", lambda *a, **k: hist)
    monkeypatch.setattr(uefa, "fetch_api", lambda *a, **k: (uefa._empty(), fx))
    assert uefa.update_cl(db, log=lambda *_: None) == 5
    assert len(data.load_matches(db, leagues=["CL"])) == 5
    assert data.load_matches(db, "fixtures").empty  # çift tahmin olmasın


def test_paper_settles_uefa_rows_from_cl_results():
    from tahmin import paper
    led = pd.DataFrame(columns=paper.COLS)
    row = {c: None for c in paper.COLS}
    row.update({"league": "UEFA", "date": pd.Timestamp("2026-12-09"), "home": "Arsenal", "away": "Club Brugge",
                "key": paper.make_key("UEFA", "2026-12-09", "Arsenal", "Club Brugge")})
    other = {**row, "home": "Chelsea", "away": "Benfica", "key": paper.make_key("UEFA", "2026-12-09", "Chelsea", "Benfica")}
    led = pd.DataFrame([row, other], columns=paper.COLS)
    matches = uefa._frame([{"league": "CL", "season": "2627", "date": pd.Timestamp("2026-12-09"),
                            "home": "Arsenal FC", "away": "Club Brugge KV", "hg": 3.0, "ag": 0.0}])
    out = paper.settle(led, matches)
    assert out.loc[0, "result"] == "H" and pd.isna(out.loc[1, "result"])


def test_api_without_token_is_skipped(monkeypatch):
    monkeypatch.delenv("FOOTBALL_DATA_ORG_TOKEN", raising=False)
    a, b = uefa.fetch_api(log=lambda *_: None)
    assert a.empty and b.empty


def test_dc_fallback_predicts_cl_matches_from_iddaa_names():
    from types import SimpleNamespace
    import numpy as np
    rng = np.random.default_rng(0)
    teams = ["Arsenal FC", "Club Brugge KV", "FC Barcelona", "Paris Saint-Germain FC", "Real Madrid CF",
             "FC Bayern München", "Chelsea FC", "SL Benfica"]
    rows = []
    for k in range(260):
        h, a = rng.choice(len(teams), 2, replace=False)
        rows.append({"league": "CL", "season": "2526", "date": pd.Timestamp("2026-01-01") - pd.Timedelta(days=int(k)),
                     "home": teams[h], "away": teams[a],
                     "hg": float(rng.poisson(1.8 if h < 3 else 1.1)), "ag": float(rng.poisson(1.0 if a < 3 else 1.3))})
    matches = uefa._frame(rows)
    ev = pd.DataFrame({"home": ["Arsenal", "Bilinmeyen FK"], "away": ["Club Brugge", "Chelsea"],
                       "start_utc": pd.to_datetime(["2026-12-09 20:00", "2026-12-09 20:00"]),
                       "competition": ["UEFA Şampiyonlar Ligi", "UEFA Şampiyonlar Ligi"],
                       "iddaa_h": [1.30, 3.0], "iddaa_d": [5.5, 3.3], "iddaa_a": [9.0, 2.4]})
    out = uefa.dc_predictions(SimpleNamespace(events=ev), matches, as_of="2026-12-08")
    assert len(out) == 1 and out.iloc[0]["league"] == "UEFA" and out.iloc[0]["home"] == "Arsenal"
    assert abs(out.iloc[0][["p_h", "p_d", "p_a"]].sum() - 1) < 1e-9
    ev["competition"] = ["UEFA Avrupa Ligi", "UEFA Avrupa Ligi"]
    assert uefa.dc_predictions(SimpleNamespace(events=ev), matches, as_of="2026-12-08").empty
