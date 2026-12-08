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


def test_update_cl_replaces_cl_fixtures_only(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    dom = data.normalize(pd.DataFrame({"Date": ["10/12/2026"], "HomeTeam": ["X"], "AwayTeam": ["Y"]}), "E0", "fixture")
    data.save_matches(dom, db, table="fixtures", replace=True)
    old_cl = uefa._frame([{"league": "CL", "season": "fixture", "date": pd.Timestamp("2026-12-09"),
                           "home": "Eski", "away": "Maç", "hg": float("nan"), "ag": float("nan")}])
    data.save_matches(old_cl, db, table="fixtures")
    hist = uefa.parse_openfootball(SAMPLE, 2025)
    new_fx = uefa._frame([{"league": "CL", "season": "fixture", "date": pd.Timestamp("2026-12-10"),
                           "home": "FC Barcelona", "away": "Paris Saint-Germain FC",
                           "hg": float("nan"), "ag": float("nan")}])
    monkeypatch.setattr(uefa, "fetch_history", lambda *a, **k: hist)
    monkeypatch.setattr(uefa, "fetch_api", lambda *a, **k: (uefa._empty(), new_fx))
    assert uefa.update_cl(db, log=lambda *_: None) == 5
    fx = data.load_matches(db, "fixtures")
    assert sorted(fx["league"]) == ["CL", "E0"] and fx[fx.league == "CL"].iloc[0]["home"] == "FC Barcelona"
    assert len(data.load_matches(db, leagues=["CL"])) == 5


def test_api_without_token_is_skipped(monkeypatch):
    monkeypatch.delenv("FOOTBALL_DATA_ORG_TOKEN", raising=False)
    a, b = uefa.fetch_api(log=lambda *_: None)
    assert a.empty and b.empty
