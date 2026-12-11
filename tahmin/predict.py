"""Yaklaşan maçlar için tahmin + value bet tespiti."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import market
from .data import SHARP_MAP, connect, load_matches

SHARP_COLS = list(SHARP_MAP)
from .features import KEYS, build_features
from .model import DixonColes
from .stacking import STACK_COLS, fit_from_backtest


def fit_league_models(matches: pd.DataFrame, as_of=None, half_life: float = 365.0,
                      train_years: float = 5.0) -> dict[str, DixonColes]:
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    models = {}
    for lg, d in matches.groupby("league"):
        d = d[d["date"] >= as_of - pd.Timedelta(days=int(365 * train_years))]
        if len(d) >= 150:
            models[lg] = DixonColes(half_life_days=half_life).fit(d, as_of=as_of)
    return models


def _load_backtest(db) -> pd.DataFrame:
    with connect(db) as con:
        try:
            return pd.read_sql("SELECT * FROM backtest", con, parse_dates=["date"])
        except Exception:
            return pd.DataFrame()


def predict_fixtures(db=None, leagues: list[str] | None = None, as_of=None,
                     half_life: float = 365.0, w_market: float = 0.0, min_edge: float = 0.03,
                     devig_method: str = "power", kelly_frac: float = 0.25, kelly_cap: float = 0.05,
                     odds_prefix: str = "odds", prob: str = "stack", snap=None) -> pd.DataFrame:
    """prob='stack': piyasa+düzeltme (backtest tablosu varsa), yoksa Dixon-Coles'a düşer.
    Döndürülen 'model_kullanilan' kolonu hangisinin kullanıldığını söyler."""
    matches = load_matches(db, leagues=leagues)
    fixtures = load_matches(db, "fixtures", leagues)
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    if not fixtures.empty:
        fixtures = fixtures[fixtures["date"] >= as_of].copy()
    if snap is not None and not matches.empty:  # football-data'da henüz olmayan maçları iddaa bülteninden ekle
        from .iddaa import iddaa_fixtures
        from .names import name_score
        ext = iddaa_fixtures(snap, matches)
        if leagues:
            ext = ext[ext["league"].isin(leagues)]
        if not fixtures.empty and not ext.empty:
            def dup(r):
                f = fixtures[(fixtures["league"] == r.league) & ((fixtures["date"] - r.date).abs() <= pd.Timedelta(days=1))]
                return any(name_score(r.home, x.home) >= 0.85 and name_score(r.away, x.away) >= 0.85 for x in f.itertuples())
            ext = ext[[not dup(r) for r in ext.itertuples()]]
        if not ext.empty:
            fixtures = pd.concat([fixtures, ext.drop(columns=["iddaa_start_utc"])], ignore_index=True) \
                if not fixtures.empty else ext.drop(columns=["iddaa_start_utc"])
            print(f"[tahmin] iddaa bülteninden {len(ext)} lig maçı eklendi (football-data fikstüründe yoktu)")
    if matches.empty or fixtures.empty:
        return pd.DataFrame()
    models = fit_league_models(matches, as_of, half_life)

    rows = []
    for r in fixtures.itertuples():
        m = models.get(r.league)
        if m is None:
            continue
        pred = m.predict(r.home, r.away)
        rows.append({"league": r.league, "date": r.date, "home": r.home, "away": r.away, **pred,
                     "bilinen_takim": r.home in m._idx and r.away in m._idx,
                     "odds_h": r.odds_h, "odds_d": r.odds_d, "odds_a": r.odds_a,
                     "bet_h": getattr(r, f"{odds_prefix}_h"), "bet_d": getattr(r, f"{odds_prefix}_d"),
                     "bet_a": getattr(r, f"{odds_prefix}_a"), "res": None,
                     **{c: getattr(r, c, np.nan) for c in SHARP_COLS}})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)

    # --- piyasa+düzeltme modeli (backtest tablosundan eğitilir)
    df["model_kullanilan"] = "Dixon-Coles"
    for c in STACK_COLS:
        df[c] = np.nan
    if prob == "stack":
        stacker = fit_from_backtest(_load_backtest(db))
        if stacker is not None:
            allm = pd.concat([matches, fixtures], ignore_index=True)
            allm = allm[allm["league"] != "CL"]  # CL'de piyasa oranı yok; iç lig özelliklerini etkilemesin
            feats = build_features(allm)
            tmp = df.merge(feats, on=KEYS, how="left")
            ok = tmp[["odds_h", "odds_d", "odds_a"]].notna().all(axis=1).to_numpy()
            if ok.any():
                sp = stacker.predict(tmp[ok])
                idx = df.index[ok]
                df.loc[idx, STACK_COLS] = sp
                df.loc[idx, "model_kullanilan"] = "Stack"

    out = []
    for r in df.to_dict("records"):
        base = np.array([r["odds_h"], r["odds_d"], r["odds_a"]], dtype=float)
        bet = np.array([r["bet_h"], r["bet_d"], r["bet_a"]], dtype=float)
        rec = {k: r[k] for k in ["league", "date", "home", "away", "p_h", "p_d", "p_a", "p_over25",
                                 "p_btts", "xg_h", "xg_a", "bilinen_takim", "model_kullanilan", *SHARP_COLS]}
        if r["model_kullanilan"] == "Stack":
            rec.update({"s_h": r["s_h"], "s_d": r["s_d"], "s_a": r["s_a"]})
        if np.isnan(base).any() or np.isnan(bet).any():
            out.append(rec)
            continue
        if r["model_kullanilan"] == "Stack":
            p = np.array([r["s_h"], r["s_d"], r["s_a"]])
        else:
            p = np.array([r["p_h"], r["p_d"], r["p_a"]])
        p_mkt = market.devig(base, devig_method)
        if w_market > 0 and r["model_kullanilan"] != "Stack":
            p = market.blend(p, p_mkt, w_market)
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
        out.append(rec)
    return pd.DataFrame(out).sort_values(["date", "league"]).reset_index(drop=True)
