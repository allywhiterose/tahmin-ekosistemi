import numpy as np
import pandas as pd

from tahmin import elo
from tahmin.iddaa import Snapshot
from datetime import datetime, timezone

RAT = pd.DataFrame({"Club": ["ManCity", "Barcelona", "Galatasaray", "AEK", "Bayern", "Atletico", "Viking", "Feyenoord"],
                    "Country": ["ENG", "ESP", "TUR", "GRE", "GER", "ESP", "NOR", "NED"],
                    "Elo": [2050., 2000., 1750., 1650., 2040., 1900., 1600., 1750.]})


def test_probs_sum_and_monotone():
    p = elo.EloParams()
    P = elo.elo_probs([-200, 0, 200], p)
    assert np.allclose(P.sum(1), 1) and P[0, 0] < P[1, 0] < P[2, 0]
    assert P[1, 0] > P[1, 2]  # ev sahibi avantajı


def test_index_matching():
    ix = elo.Index(RAT)
    assert ix.find("Manchester City")[0] == "ManCity"
    assert ix.find("Man City")[0] == "ManCity"
    assert ix.find("Bayern Münih")[0] == "Bayern"
    assert ix.find("Atletico Madrid")[0] == "Atletico"
    assert ix.find("Ath Madrid")[0] == "Atletico"
    assert ix.find("Galatasaray")[0] == "Galatasaray"
    assert ix.find("Bilinmeyen Takim FC") is None


def test_uefa_predictions():
    ev = pd.DataFrame([
        {"event_id": 1, "home": "AEK", "away": "Galatasaray", "start_utc": pd.Timestamp("2026-12-08 20:00"),
         "competition": "UEFA Şampiyonlar Ligi", "iddaa_h": 2.8, "iddaa_d": 3.3, "iddaa_a": 2.4, "iddaa_margin": 1.1},
        {"event_id": 2, "home": "Bayern Münih", "away": "Viking", "start_utc": pd.Timestamp("2026-12-08 20:00"),
         "competition": "Türkiye Süper Lig", "iddaa_h": 1.2, "iddaa_d": 6, "iddaa_a": 12, "iddaa_margin": 1.1}])
    snap = Snapshot(fetched_at=datetime.now(timezone.utc), events=ev)
    d = elo.uefa_predictions(snap, RAT, elo.EloParams())
    assert len(d) == 1 and d.iloc[0]["league"] == "UEFA"          # yalnızca UEFA maçı alınır
    assert abs(d[["p_h", "p_d", "p_a"]].iloc[0].sum() - 1) < 1e-9
    assert elo.is_uefa_comp("UEFA Avrupa Ligi") and not elo.is_uefa_comp("UEFA Gençlik Ligi")


def test_stale_ratings_lean_on_market(monkeypatch):
    """Bayat (45+ gün) Elo'da piyasa ağırlığı en az 0.8 olur ve etiket 'bayat' der."""
    import pandas as pd
    from tahmin import elo
    ev = pd.DataFrame([{"competition": "UEFA Şampiyonlar Ligi", "home": "Arsenal", "away": "LASK",
                        "iddaa_h": 1.5, "iddaa_d": 4.0, "iddaa_a": 6.0,
                        "start_utc": pd.Timestamp("2026-12-10 20:00")}])

    class Snap:
        events = ev
    rat = pd.DataFrame({"Club": ["Arsenal", "LASK"], "Country": ["ENG", "AUT"], "Elo": [2050.0, 1420.0]})
    fresh = rat.copy(); fresh.attrs["age_days"] = 0
    stale = rat.copy(); stale.attrs["age_days"] = 300
    pf = elo.uefa_predictions(Snap, fresh, elo.EloParams(shrink=0.5))
    ps = elo.uefa_predictions(Snap, stale, elo.EloParams(shrink=0.5))
    assert ps.iloc[0]["model_kullanilan"] == "Elo(bayat)+piyasa"
    assert pf.iloc[0]["model_kullanilan"] == "Elo+piyasa"
    # bayatta model piyasaya daha yakın
    assert abs(ps.iloc[0]["p_h"] - ps.iloc[0]["m_h"]) <= abs(pf.iloc[0]["p_h"] - pf.iloc[0]["m_h"]) + 1e-9
