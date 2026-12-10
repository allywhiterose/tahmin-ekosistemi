"""Kupon üretici: iddaa oranına göre value bulunan maçlardan küçük, disiplinli bir kupon.

Neden küçük? Kupondaki her bacak iddaa marjını (~%17-22) tekrar öder; bacak sayısı arttıkça
beklenen değer hızla düşer. Bu yüzden varsayılan en fazla 3 bacak ve yalnızca value bacaklar.
Uygun bacak yoksa kupon ÜRETİLMEZ (zorla kupon yapmak zararı garanti eder).
"""
from __future__ import annotations

import pandas as pd

from . import market
from .config import CORE_LEAGUES

PICK_TR = {"H": "MS 1", "D": "MS X", "A": "MS 2"}

# Disiplin kuralları (araştırma: marj her bacakta çarpılır, Kelly/edge tahmini şişkindir)
MAX_LEGS = 2          # en fazla 2 bacak; çoğu gün tek maç daha az marj öder
MAX_TOTAL_ODDS = 10.0  # toplam oran üst sınırı
MAX_EDGE = 0.12       # bunun üstü büyük olasılıkla kalibrasyon hatasıdır (mlb-sharp kuralı)
MIN_LEG_PROB = 0.35   # bacak başına en az %35 olasılık (uzun şanslardan kaçın)
UNTESTED_1X2_EDGE = 0.08   # backtest'i olmayan kaynaklar: UEFA yedek modeli, ek ligler
UNTESTED_SIDE_EDGE = 0.10
CORE_SIDE_EDGE = 0.06


def tested(league) -> bool:
    """Backtest/Stack ile doğrulanmış çekirdek ligler mi?"""
    return league in CORE_LEAGUES


def trim_legs(legs: pd.DataFrame, odds_col: str, max_legs: int = MAX_LEGS,
              max_odds: float = MAX_TOTAL_ODDS) -> pd.DataFrame:
    """En iyi max_legs bacağı al; toplam oran sınırı aşılırsa en zayıf (sondaki) bacağı at, en az 1 kalsın."""
    legs = legs.head(max_legs)
    while len(legs) > 1 and float(legs[odds_col].prod()) > max_odds:
        legs = legs.iloc[:-1]
    return legs


def candidate_legs(pred: pd.DataFrame, min_edge: float = 0.03, max_edge: float = MAX_EDGE,
                   min_prob: float = MIN_LEG_PROB) -> pd.DataFrame:
    """Value bacaklar. max_edge üstü 'şüpheli' (çoğu zaman model hatası), min_prob altı çok riskli."""
    if pred.empty or "iddaa_edge" not in pred.columns:
        return pd.DataFrame()
    d = pred[pred["iddaa_edge"].notna()].copy()
    floor = d["league"].astype(object).map(lambda lg: min_edge if tested(lg) else max(min_edge, UNTESTED_1X2_EDGE)).astype(float)
    d = d[(d["iddaa_edge"] >= floor) & (d["iddaa_edge"] <= max_edge)]
    if "bilinen_takim" in d.columns:
        d = d[d["bilinen_takim"] == True]  # noqa: E712
    pick_p = []
    for r in d.itertuples():
        stack = getattr(r, "model_kullanilan", "") == "Stack" and pd.notna(getattr(r, "s_h", float("nan")))
        pr = ([r.s_h, r.s_d, r.s_a] if stack else [r.p_h, r.p_d, r.p_a])["HDA".index(r.iddaa_pick)]
        pick_p.append(pr)
    d["pick_p"] = pick_p
    d = d[d["pick_p"] >= min_prob]
    d["secim"] = d["iddaa_pick"].map(PICK_TR)
    return d.sort_values("iddaa_edge", ascending=False).reset_index(drop=True)


def build_coupon(pred: pd.DataFrame, max_legs: int = MAX_LEGS, min_edge: float = 0.03, max_edge: float = MAX_EDGE,
                 min_prob: float = MIN_LEG_PROB, bankroll: float = 1000.0, kelly_frac: float = 0.25,
                 kelly_cap: float = 0.05) -> dict:
    legs = candidate_legs(pred, min_edge, max_edge, min_prob)
    legs = trim_legs(legs, "iddaa_odds", max_legs) if not legs.empty else legs
    if legs.empty:
        return {"legs": legs, "n": 0}
    odds = float(legs["iddaa_odds"].prod())
    p = float(legs["pick_p"].prod())  # bacakların bağımsız olduğu varsayımıyla
    ev = p * odds - 1
    frac = float(market.kelly_fraction(p, odds, kelly_frac, kelly_cap)) if ev > 0 else 0.0
    return {"legs": legs, "n": len(legs), "odds": odds, "p": p, "ev": ev,
            "stake": round(frac * bankroll, 0), "stake_frac": frac}


def format_coupon(c: dict) -> str:
    if c["n"] == 0:
        return "Uygun value bacak yok -> kupon önerilmiyor."
    lines = []
    for r in c["legs"].itertuples():
        lines.append(f"  {r.date:%d.%m} {r.league} | {r.home} - {r.away} | {r.secim} @ {r.iddaa_odds:.2f} "
                     f"| model %{r.pick_p * 100:.0f} | edge %{r.iddaa_edge * 100:+.1f}")
    lines.append(f"  Toplam oran {c['odds']:.2f} | birleşik olasılık %{c['p'] * 100:.1f} | "
                 f"beklenen değer %{c['ev'] * 100:+.1f} | önerilen stake {c['stake']:.0f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- yan marketler dahil karma kupon
# Yan marketlerde (alt/üst, KG, handikap...) model piyasayı yendiğini henüz kanıtlamadı. Bu yüzden:
#  - yalnızca TAM MAÇ marketleri (güven "orta"); yarı marketleri yaklaşık olduğu için öneriye girmez
#  - olasılık modelin %50'si + marjsız piyasanın %50'si (blend_p); edge bu karışımdan hesaplanır
#  - 1_1 (MS) satırı çıkarılır: MS 1X2 için zaten Stack modeli var
#  - bir maçtan en fazla 1 bacak (aynı maçın bacakları bağımsız değildir)
SIDE_MAX_EDGE = 0.12


def side_candidates(scan: pd.DataFrame, min_edge: float = CORE_SIDE_EDGE, max_edge: float = SIDE_MAX_EDGE,
                    min_prob: float = MIN_LEG_PROB) -> pd.DataFrame:
    if scan is None or scan.empty or "blend_edge" not in scan.columns:
        return pd.DataFrame()
    d = scan[(scan["guven"] == "orta") & (scan["mkey"] != "1_1") & scan["blend_p"].notna()].copy()
    lg = d["league"] if "league" in d.columns else pd.Series("", index=d.index)
    floor = lg.astype(object).map(lambda x: min_edge if tested(x) else max(min_edge, UNTESTED_SIDE_EDGE)).astype(float)
    d = d[(d["blend_edge"] >= floor) & (d["blend_edge"] <= max_edge) & (d["blend_p"] >= min_prob)]
    d = d[(d["oran"] >= 1.10) & (d["oran"] <= 6.0)]
    return d.sort_values("blend_edge", ascending=False).reset_index(drop=True)


def mixed_candidates(pred: pd.DataFrame, scan: pd.DataFrame, min_edge: float = 0.03) -> pd.DataFrame:
    """1X2 value bacakları + yan market bacakları, ortak şemada, maç başına en iyi 1 bacak."""
    rows = []
    for r in candidate_legs(pred, min_edge).itertuples():
        rows.append({"date": r.date, "league": r.league, "mac": f"{r.home} - {r.away}",
                     "market": "Maç Sonucu", "secim": r.secim, "oran": float(r.iddaa_odds),
                     "p": float(r.pick_p), "edge": float(r.iddaa_edge), "kaynak": "1X2 (Stack)"})
    for r in side_candidates(scan).itertuples():
        rows.append({"date": r.tarih, "league": getattr(r, "league", ""), "mac": r.mac,
                     "market": r.market + (f" {r.sov:g}" if isinstance(r.sov, (int, float)) and pd.notna(r.sov) else ""), "secim": r.secim, "oran": float(r.oran),
                     "p": float(r.blend_p), "edge": float(r.blend_edge), "kaynak": "yan market (DC+piyasa)"})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows).sort_values("edge", ascending=False)
    return d.drop_duplicates("mac").reset_index(drop=True)


def build_mixed_coupon(pred: pd.DataFrame, scan: pd.DataFrame, max_legs: int = MAX_LEGS, min_edge: float = 0.03,
                       bankroll: float = 1000.0, kelly_frac: float = 0.25, kelly_cap: float = 0.05) -> dict:
    legs = mixed_candidates(pred, scan, min_edge)
    legs = trim_legs(legs, "oran", max_legs) if not legs.empty else legs
    if legs.empty:
        return {"legs": legs, "n": 0}
    odds = float(legs["oran"].prod())
    p = float(legs["p"].prod())
    ev = p * odds - 1
    frac = float(market.kelly_fraction(p, odds, kelly_frac, kelly_cap)) if ev > 0 else 0.0
    return {"legs": legs, "n": len(legs), "odds": odds, "p": p, "ev": ev,
            "stake": round(frac * bankroll, 0), "stake_frac": frac}
