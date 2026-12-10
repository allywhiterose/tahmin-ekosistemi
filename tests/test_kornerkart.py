import numpy as np
import pandas as pd

from tahmin import kornerkart as kk


def _matches(team_effect: bool, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(16)]
    strength = {t: (0.6 + 0.8 * i / 15 if team_effect else 1.0) for i, t in enumerate(teams)}
    rows = []
    d0 = pd.Timestamp("2023-08-01")
    for k in range(1400):
        h, a = rng.choice(teams, 2, replace=False)
        mh, ma = 5.3 * strength[h] / strength[a] ** 0.5, 4.4 * strength[a] / strength[h] ** 0.5
        rows.append({"league": "E0", "date": d0 + pd.Timedelta(days=k // 1.3), "home": h, "away": a,
                     "h_corn": rng.poisson(mh), "a_corn": rng.poisson(ma),
                     "h_yel": rng.poisson(1.8), "a_yel": rng.poisson(2.0), "h_red": 0, "a_red": rng.binomial(1, 0.05)})
    return pd.DataFrame(rows)


def test_coverage_counts_cards():
    cov = kk.coverage(_matches(True))
    r = cov.iloc[0]
    assert r["korner_veri"] == 1400 and r["kart_veri"] == 1400
    assert 3.0 < r["kart_ort"] < 5.0


def test_team_model_beats_average_only_when_effect_exists():
    ev_yes = kk.evaluate(kk.walk_forward(_matches(True), "korner", months=6), "korner")
    ev_no = kk.evaluate(kk.walk_forward(_matches(False), "korner", months=6), "korner")
    yes = ev_yes[ev_yes["lig"] == "E0"].iloc[0]
    no = ev_no[ev_no["lig"] == "E0"].iloc[0]
    assert yes["ort_kazanc_%"] > 2 and yes["korelasyon"] > 0.2
    assert no["ort_kazanc_%"] < 1.5  # etki yokken model ortalamayı geçmemeli (sadece gürültü)


def test_nb_over_matches_poisson_when_no_overdispersion():
    from scipy import stats
    mu = np.array([9.0, 11.0])
    assert np.allclose(kk.nb_over(mu, 1.0, 9.5), stats.poisson.sf(9, mu))
    assert (kk.nb_over(mu, 1.8, 9.5) != stats.poisson.sf(9, mu)).all()


def test_iddaa_markets_filter():
    class S:
        markets = pd.DataFrame([
            {"event_id": 1, "mkey": "2_48", "mname": "Korner Alt/Üst", "sov": 9.5, "outcome": "Üst", "odd": 1.9, "margin": 1.08},
            {"event_id": 1, "mkey": "2_48", "mname": "Korner Alt/Üst", "sov": 9.5, "outcome": "Alt", "odd": 1.8, "margin": 1.08},
            {"event_id": 1, "mkey": "2_101", "mname": "Alt/Üst", "sov": 2.5, "outcome": "Üst", "odd": 1.9, "margin": 1.08}])
    im = kk.iddaa_markets(S)
    assert list(im["mkey"]) == ["2_48"] and im.iloc[0]["mac"] == 1
