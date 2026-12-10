"""Risk profili kuponlarının kağıt üzerinde (para yatırmadan) takibi: hangi profil gerçekten ne yapıyor?

Her gün her profilin kuponu MAÇLAR BAŞLAMADAN bir kez kaydedilir (sonradan değiştirilmez), sonuçlar gelince
tam maç skoruyla (hg, ag) değerlendirilir. Bacak sonucu, kuponu fiyatlayan aynı fonksiyonla bulunur: skor
matrisinin tüm ağırlığı gerçek skora konur, seçimin olasılığı 1 ise tuttu, 0 ise yattı.

Depolama: paper defteriyle aynı GitHub 'ledger' dalı, ledger/profiles.csv (LEDGER_GH_TOKEN yoksa yerel dosya).
"""
from __future__ import annotations

import base64
import io
import os
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import markets as mk
from . import paper
from .config import DATA_DIR

GH_FILE = "ledger/profiles.csv"
LOCAL = Path(os.environ.get("PROFILE_LEDGER_PATH", DATA_DIR / "profiles.csv"))
COLS = ["coupon_id", "day", "profile", "stake_pct", "total_odds", "p", "ev", "ev_piyasa",
        "league", "date", "home", "away", "kickoff", "mkey", "sov", "market", "secim", "oran",
        "blend_p", "fair_p", "recorded_at", "leg_result"]
_st = {"sha": None, "persistent": False}


def load() -> pd.DataFrame:
    if os.environ.get("LEDGER_GH_TOKEN"):
        try:
            paper._ensure_branch()
            j = paper._gh("GET", f"contents/{GH_FILE}?ref={paper.BRANCH}")
            _st.update(sha=j["sha"], persistent=True)
            return pd.read_csv(io.StringIO(base64.b64decode(j["content"]).decode()), dtype={"coupon_id": str})
        except urllib.error.HTTPError as e:
            if e.code == 404:
                _st.update(sha=None, persistent=True)
                return pd.DataFrame(columns=COLS)
            _st["persistent"] = False
        except Exception:
            _st["persistent"] = False
    if LOCAL.exists():
        return pd.read_csv(LOCAL, dtype={"coupon_id": str})
    return pd.DataFrame(columns=COLS)


def save(df: pd.DataFrame) -> None:
    df = df.reindex(columns=COLS)
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LOCAL, index=False)
    if not _st["persistent"]:
        return
    body = {"message": f"profiles {datetime.now(timezone.utc):%Y-%m-%d %H:%M}Z", "branch": paper.BRANCH,
            "content": base64.b64encode(df.to_csv(index=False).encode()).decode()}
    if _st["sha"]:
        body["sha"] = _st["sha"]
    try:
        try:
            res = paper._gh("PUT", f"contents/{GH_FILE}", body)
        except urllib.error.HTTPError as e:
            if e.code not in (409, 422):
                raise
            body["sha"] = paper._gh("GET", f"contents/{GH_FILE}?ref={paper.BRANCH}")["sha"]
            res = paper._gh("PUT", f"contents/{GH_FILE}", body)
        _st["sha"] = res["content"]["sha"]
    except Exception as exc:
        print(f"[profil] GitHub'a yazılamadı: {type(exc).__name__} {getattr(exc, 'code', '')}")


def record(led: pd.DataFrame, res: list[dict], day: str, now: datetime | None = None) -> tuple[pd.DataFrame, int]:
    """Bugünün profil kuponlarını ekler. Aynı gün+profil zaten kayıtlıysa DOKUNMAZ (sonradan seçim yok)."""
    now = now or datetime.now(timezone.utc)
    have = set(led["coupon_id"].astype(str)) if not led.empty else set()
    rows = []
    for c in res:
        if not c.get("n"):
            continue
        cid = f"{day}-{c['profil'].key}"
        if cid in have:
            continue
        for r in c["legs"].itertuples():
            rows.append({"coupon_id": cid, "day": day, "profile": c["profil"].key, "stake_pct": c["profil"].stake_pct,
                         "total_odds": c["odds"], "p": c["p"], "ev": c["ev"], "ev_piyasa": c["ev_piyasa"],
                         "league": r.league, "date": pd.Timestamp(r.tarih).strftime("%Y-%m-%d"),
                         "home": r.home, "away": r.away, "kickoff": r.kickoff, "mkey": r.mkey, "sov": r.sov,
                         "market": r.market, "secim": r.secim, "oran": r.oran, "blend_p": r.blend_p,
                         "fair_p": r.fair_p, "recorded_at": now.strftime("%Y-%m-%d %H:%M"), "leg_result": np.nan})
    if not rows:
        return led, 0
    new = pd.DataFrame(rows, columns=COLS)
    out = new if led.empty else pd.concat([led, new], ignore_index=True)
    return out, len({r["coupon_id"] for r in rows})


def leg_won(mkey: str, sov, secim: str, hg: int, ag: int) -> float:
    """Tam maç skoruna göre bacak tuttu mu? (1/0; market tanınmıyorsa NaN)."""
    n = max(hg, ag) + 2
    P = np.zeros((n, n))
    P[int(hg), int(ag)] = 1.0
    s = None if sov is None or (isinstance(sov, float) and np.isnan(sov)) or sov == "" else float(sov)
    v = mk.price_event(P, max(hg, 0.1), max(ag, 0.1)).get((mkey, s, secim))
    return float(round(v[0])) if v else np.nan


def settle(led: pd.DataFrame, matches: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Skoru bilinen bacakları sonuçlandırır. Yerel ligler birebir anahtarla, UEFA ad benzerliği + ±1 gün ile."""
    if led.empty or matches.empty:
        return led, 0
    from .names import name_score
    led = led.copy()
    led["leg_result"] = pd.to_numeric(led["leg_result"], errors="coerce")
    m = matches.dropna(subset=["hg", "ag"]).copy()
    m["date"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d")
    exact = {(r.league, r.date, r.home, r.away): (int(r.hg), int(r.ag)) for r in m.itertuples()}
    cl = m[m["league"] == "CL"]
    done = 0
    for i in led.index[led["leg_result"].isna()]:
        r = led.loc[i]
        sc = exact.get((r["league"], str(r["date"])[:10], r["home"], r["away"]))
        if sc is None and r["league"] == "UEFA" and not cl.empty:
            d = pd.Timestamp(str(r["date"])[:10])
            for x in cl[(pd.to_datetime(cl["date"]) - d).abs() <= pd.Timedelta(days=1)].itertuples():
                if name_score(r["home"], x.home) >= 0.85 and name_score(r["away"], x.away) >= 0.85:
                    sc = (int(x.hg), int(x.ag))
                    break
        if sc is None:
            continue
        led.at[i, "leg_result"] = leg_won(r["mkey"], r["sov"], r["secim"], *sc)
        done += pd.notna(led.at[i, "leg_result"])
    return led, int(done)


def coupons(led: pd.DataFrame) -> pd.DataFrame:
    """Bacak satırlarından kupon tablosu: sonuç 1 (tuttu) / 0 (yattı) / NaN (bekliyor)."""
    if led.empty:
        return pd.DataFrame(columns=["coupon_id", "day", "profile", "total_odds", "p", "ev", "ev_piyasa", "n", "result"])
    led = led.copy()
    led["leg_result"] = pd.to_numeric(led["leg_result"], errors="coerce")

    def res(s):
        if (s == 0).any():
            return 0.0
        return 1.0 if s.notna().all() else np.nan
    g = led.groupby("coupon_id", sort=False)
    out = g.agg(day=("day", "first"), profile=("profile", "first"), total_odds=("total_odds", "first"),
                p=("p", "first"), ev=("ev", "first"), ev_piyasa=("ev_piyasa", "first"), n=("mkey", "size"))
    out["result"] = g["leg_result"].apply(res)
    return out.reset_index()


def report(led: pd.DataFrame) -> pd.DataFrame:
    """Profil başına: kupon, sonuçlanan, tutan, tutma oranı (beklenen ile), 1 birim sabit stake ile ROI."""
    from .profiles import PROFILES
    c = coupons(led)
    rows = []
    for pr in PROFILES:
        x = c[c["profile"] == pr.key]
        s = x[x["result"].notna()]
        won = s[s["result"] == 1]
        roi = (won["total_odds"].sum() - len(s)) / len(s) if len(s) else np.nan
        rows.append({"profil": pr.ad, "kupon": len(x), "sonuclanan": len(s), "tutan": len(won),
                     "tutma": len(won) / len(s) if len(s) else np.nan,
                     "beklenen_tutma": s["p"].mean() if len(s) else np.nan, "roi": roi,
                     "beklenen_roi_piyasa": s["ev_piyasa"].mean() if len(s) else np.nan})
    return pd.DataFrame(rows)


def format_report(rep: pd.DataFrame) -> str:
    lines = []
    for r in rep.itertuples():
        if not r.sonuclanan:
            lines.append(f"{r.profil}: {r.kupon} kupon, henüz sonuçlanan yok")
            continue
        lines.append(f"{r.profil}: {r.sonuclanan} sonuçlandı, {r.tutan} tuttu (%{r.tutma * 100:.0f}, "
                     f"beklenen %{r.beklenen_tutma * 100:.0f}) | ROI %{r.roi * 100:+.1f} "
                     f"(piyasa beklentisi %{r.beklenen_roi_piyasa * 100:+.1f})")
    return "\n".join(lines)
