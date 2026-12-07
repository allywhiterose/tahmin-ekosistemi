"""Yaklaşan maçlar için tahmin + value bet tespiti."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import market
from .data import load_matches
from .model import DixonColes


def fit_league_models(matches: pd.DataFrame, as_of=None, half_life: float = 365.0,
                      train_years: float = 5.0) -> dict[str, DixonColes]:
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    models = {}
    for lg, d in matches.groupby("league"):
        d = d[d["date"] >= as_of - pd.Timedelta(days=int(365 * train_years))]
        if len(d) >= 150:
            models[lg] = DixonColes(half_life_days=half_life).fit(d, as_of=as_of)
    return models


def predict_fixtures(db=None, leagues: list[str] | None = None, as_of=None,
                     half_life: float = 365.0, w_market: float = 0.0, min_edge: float = 0.03,
                     devig_method: str = "power", kelly_frac: float = 0.25, kelly_cap: float = 0.05,
                     odds_prefix: str = "odds") -> pd.DataFrame:
    matches = load_matches(db, leagues=leagues)
    fixtures = load_matches(db, "fixtures", leagues)
    if matches.empty or fixtures.empty:
        return pd.DataFrame()
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    fixtures = fixtures[fixtures["date"] >= as_of].copy()
    models = fit_league_models(matches, as_of, half_life)

    rows = []
    for r in fixtures.itertuples():
        m = models.get(r.league)
        if m is None:
            continue
        pred = m.predict(r.home, r.away)
        rec = {"league": r.league, "date": r.date, "home": r.home, "away": r.away, **pred,
               "bilinen_takim": r.home in m._idx and r.away in m._idx}
        base = np.array([r.odds_h, r.odds_d, r.odds_a], dtype=float)
        bet = np.array([getattr(r, f"{odds_prefix}_h"), getattr(r, f"{odds_prefix}_d"),
                        getattr(r, f"{odds_prefix}_a")], dtype=float)
        if np.isnan(base).any() or np.isnan(bet).any():
            rows.append(rec)
            continue
        p_model = np.array([pred["p_h"], pred["p_d"], pred["p_a"]])
        p_mkt = market.devig(base, devig_method)
        p = market.blend(p_model, p_mkt, w_market) if w_market > 0 else p_model
        ev = p * bet - 1
        k = int(ev.argmax())
        rec.update({
            "m_h": p_mkt[0], "m_d": p_mkt[1], "m_a": p_mkt[2],
            "o_h": bet[0], "o_d": bet[1], "o_a": bet[2],
            "overround": float(market.overround(base)),
            "pick": "HDA"[k], "pick_odds": bet[k], "pick_p": p[k], "edge": ev[k],
            "kelly": float(market.kelly_fraction(p[k], bet[k], kelly_frac, kelly_cap)),
            "value": bool(ev[k] >= min_edge),
        })
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["date", "league"]).reset_index(drop=True)
