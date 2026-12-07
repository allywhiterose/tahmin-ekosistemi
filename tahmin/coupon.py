"""Kupon üretici: iddaa oranına göre value bulunan maçlardan küçük, disiplinli bir kupon.

Neden küçük? Kupondaki her bacak iddaa marjını (~%17-22) tekrar öder; bacak sayısı arttıkça
beklenen değer hızla düşer. Bu yüzden varsayılan en fazla 3 bacak ve yalnızca value bacaklar.
Uygun bacak yoksa kupon ÜRETİLMEZ (zorla kupon yapmak zararı garanti eder).
"""
from __future__ import annotations

import pandas as pd

from . import market

PICK_TR = {"H": "MS 1", "D": "MS X", "A": "MS 2"}


def candidate_legs(pred: pd.DataFrame, min_edge: float = 0.03, max_edge: float = 0.20,
                   min_prob: float = 0.25) -> pd.DataFrame:
    """Value bacaklar. max_edge üstü 'şüpheli' (çoğu zaman model hatası), min_prob altı çok riskli."""
    if pred.empty or "iddaa_edge" not in pred.columns:
        return pd.DataFrame()
    d = pred[pred["iddaa_edge"].notna()].copy()
    d = d[(d["iddaa_edge"] >= min_edge) & (d["iddaa_edge"] <= max_edge)]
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


def build_coupon(pred: pd.DataFrame, max_legs: int = 3, min_edge: float = 0.03, max_edge: float = 0.20,
                 min_prob: float = 0.25, bankroll: float = 1000.0, kelly_frac: float = 0.25,
                 kelly_cap: float = 0.05) -> dict:
    legs = candidate_legs(pred, min_edge, max_edge, min_prob).head(max_legs)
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
