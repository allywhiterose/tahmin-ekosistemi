"""Sentetik lig verisi: modeli ve hattı internetsiz test etmek için.

Gerçek güçler bilindiği için şunları doğrulayabiliriz:
  * model gerçek güçleri geri bulabiliyor mu?
  * piyasa "adil" (gürültüsüz) iken model onu yenemiyor mu? (yenmemeli)
  * piyasada hata (open_noise) varsa value bet + CLV bunu yakalıyor mu?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .config import last_seasons

C0, HA0 = 0.20, 0.25


def _round_robin(n: int) -> list[list[tuple[int, int]]]:
    teams = list(range(n))
    rounds = []
    for r in range(n - 1):
        pairs = []
        for k in range(n // 2):
            a, b = teams[k], teams[n - 1 - k]
            pairs.append((a, b) if (r + k) % 2 == 0 else (b, a))
        rounds.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds


def _true_probs(lam: float, mu: float, g: int = 10) -> np.ndarray:
    P = np.outer(poisson.pmf(np.arange(g + 1), lam), poisson.pmf(np.arange(g + 1), mu))
    i, j = np.indices(P.shape)
    p = np.array([P[i > j].sum(), P[i == j].sum(), P[i < j].sum()])
    return p / p.sum()


def _odds_from_logp(logp: np.ndarray, margin: float) -> np.ndarray:
    p = np.exp(logp - logp.max())
    p /= p.sum()
    return 1.0 / (p * (1 + margin))


def generate(
    league: str = "E0",
    n_seasons: int = 4,
    n_teams: int = 20,
    seed: int = 0,
    open_noise: float = 0.0,
    close_noise: float = 0.02,
    margin: float = 0.05,
    with_fixtures: bool = True,
    return_truth: bool = False,
):
    """open_noise=0: açılış oranı adil. >0: açılış oranlarında rastgele hata (sömürülebilir piyasa)."""
    rng = np.random.default_rng(seed)
    att = rng.normal(0, 0.25, n_teams)
    dfn = rng.normal(0, 0.20, n_teams)
    names = [f"Demo{league}{i + 1:02d}" for i in range(n_teams)]
    seasons = last_seasons(n_seasons + 1)[:-1]  # tamamlanmış sezonlar (gelecek tarihli maç olmasın)
    rows = []
    fixtures = []
    truth = {}

    for s_i, season in enumerate(seasons):
        start_year = 2000 + int(season[:2])
        att = att + rng.normal(0, 0.06, n_teams)
        dfn = dfn + rng.normal(0, 0.05, n_teams)
        att -= att.mean()
        dfn -= dfn.mean()
        truth[season] = (att.copy(), dfn.copy())
        first = _round_robin(n_teams)
        second = [[(b, a) for a, b in rd] for rd in first]
        rounds = first + second
        date0 = pd.Timestamp(year=start_year, month=8, day=12)
        for r_i, rd in enumerate(rounds):
            md_date = date0 + pd.Timedelta(days=7 * r_i + int(rng.integers(0, 2)))
            for (h, a) in rd:
                lam = np.exp(C0 + HA0 + att[h] - dfn[a])
                mu = np.exp(C0 + att[a] - dfn[h])
                hg, ag = rng.poisson(lam), rng.poisson(mu)
                p_true = _true_probs(lam, mu)
                lp = np.log(p_true)
                eps_o = rng.normal(0, open_noise, 3) if open_noise > 0 else np.zeros(3)
                eps_c = 0.2 * eps_o + rng.normal(0, close_noise, 3)
                o_open = _odds_from_logp(lp + eps_o, margin)
                o_close = _odds_from_logp(lp + eps_c, margin)
                sot_h, sot_a = rng.poisson(2.3 * lam + 1.0), rng.poisson(2.3 * mu + 1.0)
                rows.append({
                    "h_sot": sot_h, "a_sot": sot_a,
                    "h_shots": sot_h + rng.poisson(5.0), "a_shots": sot_a + rng.poisson(5.0),
                    "h_corn": rng.poisson(5.5), "a_corn": rng.poisson(4.5),
                    "book_open": "PS", "book_close": "PSC",
                    "league": league, "season": season, "date": md_date,
                    "home": names[h], "away": names[a], "hg": hg, "ag": ag,
                    "res": "H" if hg > ag else ("A" if hg < ag else "D"),
                    "odds_h": o_open[0], "odds_d": o_open[1], "odds_a": o_open[2],
                    "close_h": o_close[0], "close_d": o_close[1], "close_a": o_close[2],
                    "best_h": o_open[0] * 1.02, "best_d": o_open[1] * 1.02, "best_a": o_open[2] * 1.02,
                })
        # son sezon için ekstra bir hafta "yaklaşan maç" üret
        if with_fixtures and s_i == len(seasons) - 1:
            rd = _round_robin(n_teams)[0]
            fx_date = pd.Timestamp.today().normalize() + pd.Timedelta(days=2)
            for (h, a) in rd:
                lam = np.exp(C0 + HA0 + att[h] - dfn[a])
                mu = np.exp(C0 + att[a] - dfn[h])
                lp = np.log(_true_probs(lam, mu))
                eps_o = rng.normal(0, open_noise, 3) if open_noise > 0 else np.zeros(3)
                o = _odds_from_logp(lp + eps_o, margin)
                fixtures.append({
                    "h_sot": np.nan, "a_sot": np.nan, "h_shots": np.nan, "a_shots": np.nan,
                    "h_corn": np.nan, "a_corn": np.nan, "book_open": "PS", "book_close": "",
                    "league": league, "season": "fixture", "date": fx_date,
                    "home": names[h], "away": names[a], "hg": np.nan, "ag": np.nan, "res": None,
                    "odds_h": o[0], "odds_d": o[1], "odds_a": o[2],
                    "close_h": np.nan, "close_d": np.nan, "close_a": np.nan,
                    "best_h": o[0] * 1.02, "best_d": o[1] * 1.02, "best_a": o[2] * 1.02,
                })

    matches = pd.DataFrame(rows)
    fx = pd.DataFrame(fixtures)
    if return_truth:
        return matches, fx, truth, names
    return matches, fx
