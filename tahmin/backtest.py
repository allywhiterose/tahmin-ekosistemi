"""Walk-forward backtest: her adımda sadece geçmiş veriyle modeli yeniden eğit, ileriyi tahmin et.

İki model değerlendirilir:
  * DC    : Dixon-Coles (sadece skorlar)
  * Stack : piyasa olasılığını başlangıç alıp form/dinlenme/DC farkıyla küçük düzeltme öğrenen model

Değerlendirme iki soruya cevap verir:
  1) Olasılık kalitesi: model, kapanış oranlarından çıkan piyasa olasılığına göre nerede?
  2) Bahis simülasyonu: value bet kuralı gerçekten para kazandırıyor mu, CLV pozitif mi?
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import market
from .features import build_features
from .model import DixonColes
from .stacking import STACK_COLS, add_stack

RES_IDX = {"H": 0, "D": 1, "A": 2}
PICKS = np.array(["H", "D", "A"])
DC_COLS = ["p_h", "p_d", "p_a"]
TRAIN_YEARS = 4


# --------------------------------------------------------------- walk-forward
def walk_forward(league_df: pd.DataFrame, test_start, refit_days: int = 14,
                 half_life: float = 365.0, min_train: int = 150) -> pd.DataFrame:
    df = league_df.sort_values("date").reset_index(drop=True)
    test = df[df["date"] >= test_start]
    if test.empty:
        return pd.DataFrame()
    out = []
    prev = None
    block_start = test["date"].min().normalize()
    end = test["date"].max()
    while block_start <= end:
        block_end = block_start + pd.Timedelta(days=refit_days)
        blk = test[(test["date"] >= block_start) & (test["date"] < block_end)]
        train = df[(df["date"] < block_start)
                   & (df["date"] >= block_start - pd.Timedelta(days=365 * TRAIN_YEARS))]
        if len(blk) and len(train) >= min_train:
            model = DixonColes(half_life_days=half_life).fit(train, as_of=block_start, init=prev)
            prev = model
            preds = pd.DataFrame([model.predict(r.home, r.away) for r in blk.itertuples()],
                                 index=blk.index)
            out.append(pd.concat([blk, preds], axis=1))
        block_start = block_end
    return pd.concat(out) if out else pd.DataFrame()


def run_backtest(matches: pd.DataFrame, leagues: list[str] | None = None, test_seasons: int = 2,
                 refit_days: int = 14, half_life: float = 365.0, stack: bool = True,
                 log=print) -> pd.DataFrame:
    """stack=True: DC tahminleri test öncesi dönem için de (walk-forward) üretilir, böylece
    düzeltme modeli test başlamadan önce eğitilebilir. Döner: sadece test dönemi maçları."""
    t0 = time.time()
    leagues = leagues or sorted(matches["league"].unique())
    parts = []
    for lg in leagues:
        d = matches[matches["league"] == lg]
        seasons = sorted(d["season"].unique())
        if len(seasons) <= test_seasons:
            log(f"  ! {lg}: yeterli sezon yok ({len(seasons)}), atlandı")
            continue
        test_start = d[d["season"] == seasons[-test_seasons]]["date"].min()
        # stack için ikinci sezondan itibaren DC tahmini üret (ilk sezon sadece eğitim verisi)
        use_stack = stack and len(seasons) >= test_seasons + 2
        wf_start = d[d["season"] == seasons[1]]["date"].min() if use_stack else test_start
        step = max(refit_days, 28) if use_stack else refit_days
        bt = walk_forward(d, wf_start, step, half_life)
        if bt.empty:
            continue
        bt["is_test"] = bt["date"] >= test_start
        parts.append(bt)
        log(f"  {lg}: DC walk-forward bitti ({len(bt)} maç, {time.time() - t0:.0f} sn)")
    if not parts:
        return pd.DataFrame()
    allbt = pd.concat(parts, ignore_index=True)
    if stack:
        feats = build_features(matches)
        allbt = add_stack(allbt, feats, refit_days=refit_days)
        log(f"  stack bitti ({time.time() - t0:.0f} sn)")
    else:
        for c in STACK_COLS:
            allbt[c] = np.nan
    return allbt[allbt["is_test"]].drop(columns=["is_test"]).reset_index(drop=True)


# ---------------------------------------------------------------- metrikler
def _metrics_arrays(p: np.ndarray, y: np.ndarray) -> dict:
    n = len(y)
    oh = np.eye(3)[y]
    ll = -np.log(np.clip(p[np.arange(n), y], 1e-12, 1))
    brier = ((p - oh) ** 2).sum(1)
    rps = 0.5 * ((np.cumsum(p, 1) - np.cumsum(oh, 1))[:, :2] ** 2).sum(1)
    return {"logloss": ll, "brier": brier, "rps": rps}


def _diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    return {"ll_diff": float(diff.mean()),
            "ll_diff_se": float(diff.std(ddof=1) / np.sqrt(len(diff))), "n": int(len(diff))}


def evaluate(bt: pd.DataFrame, devig_method: str = "power") -> tuple[pd.DataFrame, dict]:
    """Aynı maç alt kümesinde: DC, (varsa) Stack, piyasa (kapanış/açılış), naive.
    İkinci dönüş: log-loss farkları (negatif = model piyasadan iyi) ve standart hataları.
    stats['ll_diff'] = DC - piyasa;  stats['stack'] = Stack - piyasa (varsa)."""
    close_cols = ["close_h", "close_d", "close_a"]
    open_cols = ["odds_h", "odds_d", "odds_a"]
    d = bt.dropna(subset=close_cols + open_cols)
    if d.empty:
        d = bt.dropna(subset=open_cols)
        close_cols = open_cols
    has_stack = all(c in d.columns for c in STACK_COLS) and d[STACK_COLS].notna().all(axis=1).any()
    if has_stack:
        d = d.dropna(subset=STACK_COLS)
    y = d["res"].map(RES_IDX).to_numpy()
    freq = np.bincount(y, minlength=3) / len(y)
    probs = {
        "Dixon-Coles": d[DC_COLS].to_numpy(),
        "Piyasa (kapanış)": market.devig(d[close_cols].to_numpy(), devig_method),
        "Piyasa (açılış)": market.devig(d[open_cols].to_numpy(), devig_method),
        "Naive (frekans)": np.tile(freq, (len(y), 1)),
    }
    if has_stack:
        probs["Stack (piyasa+düzeltme)"] = d[STACK_COLS].to_numpy()
    rows, per = [], {}
    for name, p in probs.items():
        m = _metrics_arrays(p, y)
        per[name] = m["logloss"]
        rows.append({"yontem": name, "logloss": m["logloss"].mean(), "brier": m["brier"].mean(),
                     "rps": m["rps"].mean(), "n": len(y)})
    stats = _diff_stats(per["Dixon-Coles"], per["Piyasa (kapanış)"])
    if has_stack:
        stats["stack"] = _diff_stats(per["Stack (piyasa+düzeltme)"], per["Piyasa (kapanış)"])
    return pd.DataFrame(rows), stats


# --------------------------------------------------------- bahis simülasyonu
def simulate_bets(bt: pd.DataFrame, min_edge: float = 0.03, w_market: float = 0.0,
                  odds_prefix: str = "odds", kelly_frac: float = 0.25, kelly_cap: float = 0.05,
                  max_odds: float = 15.0, devig_method: str = "power", bankroll0: float = 100.0,
                  n_boot: int = 2000, seed: int = 0, prob: str = "dc") -> tuple[pd.DataFrame, dict]:
    """Her maçta en yüksek beklenen getirili sonucu seç; edge >= min_edge ise oyna.

    prob: 'dc' (Dixon-Coles) veya 'stack' (piyasa+düzeltme).
    w_market: model olasılığını açılış piyasa olasılığıyla harmanlama ağırlığı.
    odds_prefix: bahis yapılan oran ('odds' = maç öncesi, 'best' = en yüksek oran).
    CLV = oynanan_oran / kapanış_oranı - 1; SADECE açılış ve kapanış aynı bahisçiden ise
    hesaplanır (PS->PSC, B365->B365C, Avg->AvgC). 'best' oranla CLV hesaplanmaz.
    """
    base = ["odds_h", "odds_d", "odds_a"]
    bet_cols = [f"{odds_prefix}_{o}" for o in "hda"]
    pcols = STACK_COLS if prob == "stack" else DC_COLS
    empty = {"n_bets": 0, "hit_rate": np.nan, "roi": np.nan, "roi_lo": np.nan, "roi_hi": np.nan,
             "profit_units": 0.0, "avg_edge": np.nan, "avg_clv": np.nan, "n_clv": 0,
             "bankroll_end": bankroll0, "max_drawdown": 0.0}
    if any(c not in bt.columns for c in pcols):
        return pd.DataFrame(), empty
    d = bt.dropna(subset=base + bet_cols + pcols).sort_values("date").reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(), empty

    n = len(d)
    ar = np.arange(n)
    O = d[bet_cols].to_numpy()
    P_model = d[pcols].to_numpy()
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
    ok = d[close_cols].notna().all(axis=1).to_numpy() & (odds_prefix == "odds")
    if "book_open" in d.columns and "book_close" in d.columns:
        same = (d["book_open"].fillna("") + "C" == d["book_close"].fillna("")).to_numpy()
        ok = ok & same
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
    n_clv = int(bets["clv"].notna().sum())
    summary = {
        "n_bets": int(len(bets)), "hit_rate": float(bets["win"].mean()),
        "roi": float(profits.mean()), "roi_lo": float(np.percentile(boots, 2.5)),
        "roi_hi": float(np.percentile(boots, 97.5)), "profit_units": float(profits.sum()),
        "avg_edge": float(bets["edge"].mean()),
        "avg_clv": float(bets["clv"].mean()) if n_clv else np.nan, "n_clv": n_clv,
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
