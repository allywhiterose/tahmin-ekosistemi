"""Risk profilli kupon motoru: her bütçe ve risk iştahı için o günün EN İYİ MEVCUT kuponu.

Dürüstlük ilkeleri:
  * Olasılık = blend_p (model %50 + marjsız piyasa %50, piyasadan en fazla 5 puan sapma).
  * Her kuponun İKİ beklenen değeri gösterilir:
      ev        : bizim olasılığımızla
      ev_piyasa : piyasa haklıysa (marj yüzünden neredeyse her zaman negatif)
  * ev > 0 ise "DEĞER", değilse "RİSK PAYI": oynanabilir ama uzun vadede kaybettirmesi beklenir.
  * Stake bütçenin sabit, küçük bir yüzdesi. Tüm profillerin toplamı günde bütçenin %5'ini geçmez.
  * Bir maçtan en fazla 1 bacak; yarı marketleri (yaklaşık model) ve başlamış maçlar dışarıda;
    edge'i %12'yi aşan bacak "şüpheli" sayılıp atılır.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .sharp import SHARP_SOURCES

import numpy as np
import pandas as pd

LEG_MAX_EDGE = 0.12
# iddaa'daki TÜM fiyatlanabilen marketler havuza girer, ama güven sınıfına göre piyasadan sapma payı daralır:
#   basit (MS, çifte şans, alt/üst, KG)          : en fazla 5 puan  (en çok veri, model en güvenilir)
#   diğer tam maç (handikap, gol aralığı, bileşik) : en fazla 3 puan  (bağımsız Poisson varsayımına duyarlı)
#   yarı marketleri (1. yarı, İY/MS, iki yarı)     : en fazla 2 puan  (yarı dağılımı yaklaşık)
# Korner/kart gibi skordan türetilemeyen marketler fiyatlanamaz, havuza giremez.
SIMPLE_MKEYS = ("1_1", "2_92", "2_101", "2_89")
STALE_GAP = 0.08
GAP = {"basit": 0.05, "tam maç (özel)": 0.03, "yarı": 0.02}
POOL_SIZE = 30          # kombinasyon aramasına giren en iyi bacak sayısı
DAILY_CAP = 0.05        # günlük toplam stake üst sınırı (bütçe oranı)
DEGER_MIN = 0.03        # EV bunun altındaysa "değer" sayılmaz (tahmin gürültüsü)


@dataclass(frozen=True)
class Profile:
    key: str
    ad: str
    aciklama: str
    n_min: int
    n_max: int
    leg_p_min: float
    odds_min: float
    odds_max: float
    stake_pct: float      # bütçenin yüzdesi (0.02 = %2)


PROFILES = [
    Profile("tek", "Tek maç", "Tek bacak: marjı yalnızca bir kez ödersin. Uzun vadede en az kaybettiren yapı.",
            1, 1, 0.40, 1.50, 3.50, 0.015),
    Profile("banko", "Düşük risk", "1-2 yüksek olasılıklı bacak, toplam oran 1.30-2.60. Sık tutar, az kazandırır.",
            1, 2, 0.60, 1.30, 2.60, 0.020),
    Profile("dengeli", "Orta risk", "2-3 bacak, toplam oran 3-8. Tutma şansı ile kazanç dengeli.",
            2, 3, 0.40, 3.00, 8.00, 0.010),
    Profile("yuksek", "Yüksek risk", "3-4 bacak, toplam oran 10-40. Nadiren tutar; küçük stake ile oyna.",
            3, 4, 0.25, 10.0, 40.0, 0.005),
]
PROFILE_BY_KEY = {p.key: p for p in PROFILES}


def leg_pool(scan: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Tüm marketlerden oynanabilir bacak havuzu (maç başına tüm seçenekler, sonra maç başına tekilleşir)."""
    if scan is None or scan.empty or "fair_p" not in scan.columns:
        return pd.DataFrame()
    d = scan[scan["fair_p"].notna()].copy()
    for c in ("sharp_p", "sharp_tip", "sharp_src"):
        if c not in d.columns:
            d[c] = np.nan
    d = d[d["model_p"].notna() | d["sharp_p"].notna()]
    d["tur"] = np.where(d["mkey"].isin(SIMPLE_MKEYS), "basit",
                        np.where(d["guven"] == "orta", "tam maç (özel)", "yarı"))
    gap = d["tur"].map(GAP)
    # olasılık kaynağı, güvenilirlik sırasıyla
    model_p = np.clip(0.5 * d["model_p"] + 0.5 * d["fair_p"], d["fair_p"] - gap, d["fair_p"] + gap)
    deriv_p = np.clip(0.5 * d["sharp_p"] + 0.5 * d["fair_p"], d["fair_p"] - gap, d["fair_p"] + gap)
    pin = (d["sharp_tip"] == "doğrudan") & d["sharp_src"].isin(SHARP_SOURCES)
    avg = (d["sharp_tip"] == "doğrudan") & (d["sharp_src"] == "Ortalama")
    der = d["sharp_tip"] == "türetilmiş"
    d["blend_p"] = np.select([pin, avg, der], [d["sharp_p"],
                             np.clip(d["sharp_p"], d["fair_p"] - 0.05, d["fair_p"] + 0.05), deriv_p], model_p)
    d["kaynak"] = np.select([pin, avg, der], [d["sharp_src"].astype(str), "piyasa ort.", "keskin-türetilmiş"], "model")
    # Pinnacle ile iddaa 8 puandan fazla ayrışıyorsa: eski oran ya da yanlış eşleşme -> güvenme
    d = d[~(pin & ((d["sharp_p"] - d["fair_p"]).abs() > STALE_GAP))]
    d["blend_edge"] = d["blend_p"] * d["oran"] - 1
    d = d[(d["oran"] >= 1.10) & (d["oran"] <= 8.0) & (d["blend_edge"] <= LEG_MAX_EDGE)]
    now = now if now is not None else pd.Timestamp.now("UTC").tz_localize(None)
    if "kickoff" in d.columns:
        ko = pd.to_datetime(d["kickoff"], errors="coerce")
        if getattr(ko.dt, "tz", None) is not None:
            ko = ko.dt.tz_convert("UTC").dt.tz_localize(None)
        d = d[ko.isna() | (ko > now + pd.Timedelta(minutes=10))]
    if "tarih" in d.columns:
        d = d[pd.to_datetime(d["tarih"]) >= now.normalize()]
    sov = d["sov"] if "sov" in d.columns else pd.Series(None, index=d.index)
    d["bahis"] = [m + (f" {s:g}" if isinstance(s, (int, float)) and pd.notna(s) else "") for m, s in zip(d["market"], sov)]
    return d.sort_values("blend_edge", ascending=False).reset_index(drop=True)


def _evaluate(legs: pd.DataFrame) -> dict:
    odds = float(legs["oran"].prod())
    p = float(legs["blend_p"].prod())
    pf = float(legs["fair_p"].prod())
    return {"odds": odds, "p": p, "ev": p * odds - 1, "ev_piyasa": pf * odds - 1}


def best_coupon(pool: pd.DataFrame, prof: Profile) -> dict:
    """Profil kurallarına uyan, bizim olasılığımızla beklenen değeri en yüksek kupon."""
    if pool.empty:
        return {"n": 0}
    c = pool[(pool["blend_p"] >= prof.leg_p_min) & (pool["oran"] <= prof.odds_max)]
    # her maçın profile uyan en iyi bacağı
    c = c.sort_values("blend_edge", ascending=False).drop_duplicates("mac").head(POOL_SIZE).reset_index(drop=True)
    if c.empty:
        return {"n": 0}
    o, p = c["oran"].to_numpy(), c["blend_p"].to_numpy()
    best, best_ev = None, -np.inf
    for n in range(prof.n_min, min(prof.n_max, len(c)) + 1):
        for idx in combinations(range(len(c)), n):
            ix = list(idx)
            to = float(o[ix].prod())
            if not (prof.odds_min <= to <= prof.odds_max):
                continue
            ev = float(p[ix].prod()) * to - 1
            # eşit EV'de daha az bacak tercih edilir (marj daha az ödenir)
            if ev > best_ev + 1e-12:
                best, best_ev = ix, ev
    if best is None:
        return {"n": 0}
    legs = c.iloc[best].reset_index(drop=True)
    out = {"legs": legs, "n": len(legs), **_evaluate(legs)}
    # "DEĞER" yalnızca her bacağın olasılığı keskin piyasadan geliyorsa: kendi modelimiz test edilmedi
    sharp_only = legs["kaynak"].ne("model").all() if "kaynak" in legs.columns else False
    out["etiket"] = "DEĞER" if (out["ev"] > DEGER_MIN and sharp_only) else "RİSK PAYI"
    return out


def build_all(scan: pd.DataFrame, budget: float, now: pd.Timestamp | None = None) -> list[dict]:
    """Her profil için kupon + bütçeye göre TL stake ve beklenen sonuçlar."""
    pool = leg_pool(scan, now)
    res = []
    for prof in PROFILES:
        c = best_coupon(pool, prof)
        c["profil"] = prof
        if c["n"]:
            stake = max(round(budget * prof.stake_pct / 5) * 5, 0)  # 5 TL'ye yuvarla
            c["stake"] = float(stake)
            c["kazanc"] = stake * c["odds"]
            c["beklenen"] = stake * c["ev"]
            c["beklenen_piyasa"] = stake * c["ev_piyasa"]
        res.append(c)
    total = sum(c.get("stake", 0) for c in res)
    if budget > 0 and total > DAILY_CAP * budget + 1e-9:  # güvenlik: oransal küçült
        k = DAILY_CAP * budget / total
        for c in res:
            if c["n"]:
                c["stake"] = float(np.floor(c["stake"] * k))
                c["kazanc"] = c["stake"] * c["odds"]
                c["beklenen"] = c["stake"] * c["ev"]
                c["beklenen_piyasa"] = c["stake"] * c["ev_piyasa"]
    return res


def format_all(res: list[dict], budget: float) -> str:
    lines = [f"Bütçe {budget:,.0f} TL | günlük toplam risk en fazla %{DAILY_CAP * 100:.0f}"]
    for c in res:
        pr = c["profil"]
        if not c["n"]:
            lines.append(f"[{pr.ad}] uygun kombinasyon yok")
            continue
        lines.append(f"[{pr.ad}] {c['etiket']} | oran {c['odds']:.2f} | tutma %{c['p'] * 100:.1f} | "
                     f"EV %{c['ev'] * 100:+.1f} (piyasaya göre %{c['ev_piyasa'] * 100:+.1f}) | "
                     f"stake {c['stake']:.0f} TL -> {c['kazanc']:.0f} TL")
        for r in c["legs"].itertuples():
            lines.append(f"    {r.mac} | {r.bahis} | {r.secim} @{r.oran:.2f} | %{r.blend_p * 100:.0f} | {r.tur} | {r.kaynak}")
    return "\n".join(lines)


def sharp_values(scan: pd.DataFrame, min_edge: float = 0.02, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """iddaa oranı Pinnacle'ın ADİL oranından yüksek olan seçimler (doğrudan fiyatlananlar).
    Bu, kanıtlanmış tek gerçek 'değer' türüdür: kendi modelimize ihtiyaç duymaz."""
    pool = leg_pool(scan, now)
    if pool.empty:
        return pool
    v = pool[pool["kaynak"].isin(SHARP_SOURCES) & (pool["blend_edge"] >= min_edge)].copy()
    v["adil_oran"] = 1 / v["blend_p"]
    return v.sort_values("blend_edge", ascending=False).reset_index(drop=True)
