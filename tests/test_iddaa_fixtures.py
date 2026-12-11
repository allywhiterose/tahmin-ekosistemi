import pandas as pd
from types import SimpleNamespace

from tahmin import iddaa


def _matches():
    rows = []
    d = pd.Timestamp.now().normalize() - pd.Timedelta(days=30)
    for lg, ts in {"D1": ["Hamburg", "Schalke 04", "Dortmund", "Augsburg"],
                   "T1": ["Galatasaray", "Fenerbahce", "Besiktas", "Trabzonspor"],
                   "E0": ["Arsenal", "Chelsea", "Everton", "Liverpool"]}.items():
        for i in range(len(ts)):
            rows.append({"league": lg, "date": d, "home": ts[i], "away": ts[(i + 1) % len(ts)], "hg": 1, "ag": 0})
    return pd.DataFrame(rows)


def _snap(events):
    ev = pd.DataFrame(events)
    ev["start_utc"] = pd.Timestamp.now().floor("h") + pd.Timedelta(hours=6)
    for c, v in (("iddaa_h", 2.1), ("iddaa_d", 3.4), ("iddaa_a", 3.2)):
        ev[c] = v
    return SimpleNamespace(ok=True, events=ev)


def test_maps_iddaa_events_to_our_leagues():
    snap = _snap([{"home": "Hamburg", "away": "Schalke 04", "competition": "Almanya Bundesliga"},
                  {"home": "Fenerbahçe", "away": "Beşiktaş", "competition": "Türkiye Süper Lig"},
                  {"home": "Real Betis", "away": "Como 1907", "competition": "UEFA Şampiyonlar Ligi"},
                  {"home": "Bilinmeyen FC", "away": "Arsenal", "competition": "Hazırlık"}])
    fx = iddaa.iddaa_fixtures(snap, _matches())
    got = {(r.league, r.home, r.away) for r in fx.itertuples()}
    assert ("D1", "Hamburg", "Schalke 04") in got
    assert ("T1", "Fenerbahce", "Besiktas") in got
    assert len(got) == 2   # UEFA ve tanınmayan takım dışarıda
    assert (fx["book_open"] == "iddaa").all() and (fx["odds_h"] == 2.1).all()


def test_cross_league_pair_rejected():
    snap = _snap([{"home": "Arsenal", "away": "Galatasaray", "competition": "Hazırlık"}])
    assert iddaa.iddaa_fixtures(snap, _matches()).empty
