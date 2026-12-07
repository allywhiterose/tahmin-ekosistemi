"""Walk-forward backtest: her adımda sadece geçmiş veriyle modeli yeniden eğit, ileriyi tahmin et.

Değerlendirme iki soruya cevap verir:
  1) Olasılık kalitesi: model, kapanış oranlarından çıkan piyasa olasılığına göre nerede?
  2) Bahis simülasyonu: value bet kuralı gerçekten para kazandırıyor mu, CLV pozitif mi?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import market
from .model import DixonColes

RES_IDX = {"H": 0, "D": 1, "A": 2}
PICKS = np.array(["H", "D", "A"])


# --------------------------------------------------------------- walk-forward
def walk_forward(league_df: pd.DataFrame, test_start, refit_days: int = 14,
                 half_life: float = 365.0, min_train: int = 150) -> pd.DataFrame:
    df = league_df.sort_values("date").reset_index(drop=True)
    test = df[df["date"] >= test_start]
    if test.empty:
        return pd.DataFrame()
    out = []
    block_start = test["date"].min().normalize()
    end = test["date"].max()
    while block_start <= end:
        block_end = block_start + pd.Timedelta(days=refit_days)
        blk = test[(test["date"] >= block_start) & (test["date"] < block_end)]
        train = df[df["date"] < block_start]
        if len(blk) and len(train) >= min_train:
            model = DixonColes(half_life_days=half_life).fit(train, as_of=block_start)
            preds = pd.DataFrame([model.predict(r.home, r.away) for r in blk.itertuples()],
                                 index=blk.index)
            out.append(pd.concat([blk, preds], axis=1))
        block_start = block_end
    return pd.concat(out) if out else pd.DataFrame()


def run_backtest(matches: pd.DataFrame, leagues: list[str] | None = None, test_seasons: int = 2,
                 refit_days: int = 14, half_life: float = 365.0, log=print) -> pd.DataFrame:
    leagues = leagues or sorted(matches["league"].unique())
    parts = []
    for lg in leagues:
        d = matches[matches["league"] == lg]
        seasons = sorted(d["season"].unique())
        if len(seasons) <= test_seasons:
            log(f"  ! {lg}: yeterli sezon yok ({len(seasons)}), atlandı")
            continue
        test_start = d[d["season"] == seasons[-test_seasons]]["date"].min()
        log(f"  {lg}: test başlangıcı {test_start.date()}")
        bt = walk_forward(d, test_start, refit_days, half_life)
        if len(bt):
            parts.append(bt)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ---------------------------------------------------------------- metrikler
def _metrics_arrays(p: np.ndarray, y: np.ndarray) -> dict:
    n = len(y)
    oh = np.eye(3)[y]
    ll = -np.log(np.clip(p[np.arange(n), y], 1e-12, 1))
    brier = ((p - oh) ** 2).sum(1)
    rps = 0.5 * ((np.cumsum(p, 1) - np.cumsum(oh, 1))[:, :2] ** 2).sum(1)
    return {"logloss": ll, "brier": brier, "rps": rps}


def evaluate(bt: pd.DataFrame, devig_method: str = "power") -> tuple[pd.DataFrame, dict]:
    """Model vs piyasa (kapanış/açılış) vs naive. Aynı maç alt kümesinde karşılaştırır.
    İkinci dönüş: model-piyasa log-loss farkı (negatif = model daha iyi) ve standart hatası."""
    close_cols = ["close_h", "close_d", "close_a"]
    open_cols = ["odds_h", "odds_d", "odds_a"]
    d = bt.dropna(subset=close_cols + open_cols).copy()
    if d.empty:
        d = bt.dropna(subset=open_cols).copy()
        close_cols = open_cols
    y = d["res"].map(RES_IDX).to_numpy()
    p_model = d[["p_h", "p_d", "p_a"]].to_numpy()
    p_close = market.devig(d[close_cols].to_numpy(), devig_method)
    p_open = market.devig(d[open_cols].to_numpy(), devig_method)
    freq = np.bincount(y, minlength=3) / len(y)
    p_naive = np.tile(freq, (len(y), 1))

    rows, per_match = [], {}
    for name, p in [("Model", p_model), ("Piyasa (kapanış)", p_close),
                    ("Piyasa (açılış)", p_open), ("Naive (frekans)", p_naive)]:
        m = _metrics_arrays(p, y)
        per_match[name] = m["logloss"]
        rows.append({"yontem": name, "logloss": m["logloss"].mean(),
                     "brier": m["brier"].mean(), "rps": m["rps"].mean(), "n": len(y)})
    diff = per_match["Model"] - per_match["Piyasa (kapanış)"]
    stats = {"ll_diff": float(diff.mean()), "ll_diff_se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
             "n": int(len(diff))}
    return pd.DataFrame(rows), stats


# --------------------------------------------------------- bahis simülasyonu
def simulate_bets(bt: pd.DataFrame, min_edge: float = 0.03, w_market: float = 0.0,
                  odds_prefix: str = "odds", kelly_frac: float = 0.25, kelly_cap: float = 0.05,
                  max_odds: float = 15.0, devig_method: str = "power", bankroll0: float = 100.0,
                  n_boot: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Her maçta en yüksek beklenen getirili sonucu seç; edge >= min_edge ise oyna.

    w_market: model olasılığını açılış piyasa olasılığıyla harmanlama ağırlığı.
    odds_prefix: bahis yapılan oran ('odds' = maç öncesi, 'best' = en yüksek oran).
    Kapanış oranı varsa CLV = oynanan_oran / kapanış_oranı - 1 (aynı sonuç için).
    CLV > 0: piyasanın kapanışta gittiği fiyattan daha iyisini almışsın demektir.
    """
    base = ["odds_h", "odds_d", "odds_a"]
    bet_cols = [f"{odds_prefix}_{o}" for o in "hda"]
    d = bt.dropna(subset=base + bet_cols).sort_values("date").reset_index(drop=True)
    empty = {"n_bets": 0, "hit_rate": np.nan, "roi": np.nan, "roi_lo": np.nan, "roi_hi": np.nan,
             "profit_units": 0.0, "avg_edge": np.nan, "avg_clv": np.nan, "bankroll_end": bankroll0,
             "max_drawdown": 0.0}
    if d.empty:
        return pd.DataFrame(), empty

    n = len(d)
    ar = np.arange(n)
    O = d[bet_cols].to_numpy()
    P_model = d[["p_h", "p_d", "p_a"]].to_numpy()
    P_mkt = market.devig(d[base].to_numpy(), devig_method)
    P = market.blend(P_model, P_mkt, w_market) if w_market > 0 else P_model
    EV = P * O - 1
    k = EV.argmax(1)
    ev, odds = EV[ar, k], O[ar, k]
    sel = (ev >= min_edge) & (odds <= max_odds)
    if not sel.any():
        return pd.DataFrame(), empty

    y = d["res"].map(RES_IDX).to_numpy()
    win = k == y
    close_cols = ["close_h", "close_d", "close_a"]
    clv = np.full(n, np.nan)
    ok = d[close_cols].notna().all(axis=1).to_numpy()
    if ok.any():
        Cc = d.loc[ok, close_cols].to_numpy()
        clv[ok] = odds[ok] / Cc[np.arange(ok.sum()), k[ok]] - 1

    bets = d.loc[sel, ["league", "date", "home", "away", "res"]].copy()
    bets["pick"] = PICKS[k[sel]]
    bets["odds"] = odds[sel]
    bets["p_used"] = P[ar, k][sel]
    bets["edge"] = ev[sel]
    bets["win"] = win[sel]
    bets["profit"] = np.where(win[sel], odds[sel] - 1, -1.0)
    bets["clv"] = clv[sel]
    bets["kelly"] = market.kelly_fraction(P[ar, k][sel], odds[sel], kelly_frac, kelly_cap)

    # sıralı Kelly bankroll simülasyonu
    bank, curve = bankroll0, []
    for r in bets.itertuples():
        stake = bank * r.kelly
        bank += stake * (r.odds - 1) if r.win else -stake
        curve.append(bank)
    bets["bankroll"] = curve
    peak = np.maximum.accumulate(curve)
    dd = float(((peak - curve) / peak).max())

    profits = bets["profit"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(profits, size=(n_boot, len(profits))).mean(axis=1)
    summary = {
        "n_bets": int(len(bets)), "hit_rate": float(bets["win"].mean()),
        "roi": float(profits.mean()), "roi_lo": float(np.percentile(boots, 2.5)),
        "roi_hi": float(np.percentile(boots, 97.5)), "profit_units": float(profits.sum()),
        "avg_edge": float(bets["edge"].mean()), "avg_clv": float(np.nanmean(bets["clv"])) if ok.any() else np.nan,
        "bankroll_end": float(bank), "max_drawdown": dd,
    }
    return bets.reset_index(drop=True), summary


def sweep(bt: pd.DataFrame, edges=(0.0, 0.03, 0.05, 0.08), blends=(0.0, 0.25, 0.5, 0.75),
          **kw) -> pd.DataFrame:
    rows = []
    for w in blends:
        for e in edges:
            _, s = simulate_bets(bt, min_edge=e, w_market=w, n_boot=500, **kw)
            rows.append({"harman_w": w, "min_edge": e, **s})
    return pd.DataFrame(rows)
