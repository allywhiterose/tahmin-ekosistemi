"""iddaa bülten verisi (resmî olmayan, herkese açık JSON uç noktaları).

Kaynak: https://sportsbookv2.iddaa.com/sportsbook  (events, competitions, get_market_config)
Bu API'nin belgesi/garantisi yoktur; yapısı değişebilir veya yurt dışı IP'lerini engelleyebilir.
Bu yüzden her adım savunmacıdır: ayrıştırılamayan veya şüpheli oran ASLA gösterilmez,
her oranın çekilme zamanı tutulur ve veri alınamazsa bunu açıkça bildiririz.

Doğrulama kuralları (bir maçın 1X2 oranı bunlardan birini bile geçemezse atılır):
  * üç sonuç da 1.01 .. 200 arasında sayı
  * 1/oran toplamı (marj) 1.00 .. 1.50 arasında
  * maç başlamamış (başlangıç zamanı şimdiden sonra)
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from .names import name_score, norm

BASE = "https://sportsbookv2.iddaa.com/sportsbook"
HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36",
}
TTL_SECONDS = 120          # önbellek ömrü
MAX_STALE_SECONDS = 600    # çekim başarısızsa, eski veri en fazla bu kadar kullanılır
MIN_MARGIN, MAX_MARGIN = 1.00, 1.50
MATCH_THRESHOLD = 0.80

_lock = threading.Lock()
_cache: dict = {"t": 0.0, "snap": None}


@dataclass
class Snapshot:
    fetched_at: datetime                       # UTC
    events: pd.DataFrame                       # geçerli 1X2 oranlı maçlar
    n_events: int = 0                          # bültendeki toplam etkinlik
    n_rejected: int = 0                        # doğrulamayı geçemeyen
    markets: pd.DataFrame = field(default_factory=pd.DataFrame)   # tüm marketler (uzun tablo)
    error: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def age_seconds(self) -> float:
        return (datetime.now(timezone.utc) - self.fetched_at).total_seconds()

    @property
    def ok(self) -> bool:
        return self.error is None and not self.events.empty


# ----------------------------------------------------------------- HTTP
def _get_json(path: str, params: dict | None = None, timeout: int = 20):
    url = f"{BASE}/{path}"
    if params:
        url += "?" + "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _data(payload):
    return payload.get("data", payload) if isinstance(payload, dict) else payload


# ------------------------------------------------------------ ayrıştırma
def _event_time(d) -> datetime | None:
    """d: epoch (saniye veya milisaniye) -> UTC datetime."""
    try:
        x = float(d)
    except (TypeError, ValueError):
        return None
    if x > 1e12:
        x /= 1000.0
    if x < 1e9:
        return None
    return datetime.fromtimestamp(x, tz=timezone.utc)


def _result_market_keys(config: dict | None) -> set[str]:
    """Market config'inde adı 'Maç Sonucu' olan (t_st) anahtarları."""
    keys = set()
    markets = (config or {}).get("m", {}) if isinstance(config, dict) else {}
    for key, meta in markets.items():
        name = meta.get("n") if isinstance(meta, dict) else None
        if name and norm(name) == "mac sonucu":
            keys.add(str(key))
    return keys


def _outcomes_1x2(outcomes: list[dict]) -> tuple[float, float, float] | None:
    by_name = {}
    for o in outcomes or []:
        by_name[str(o.get("n", "")).strip()] = o.get("odd")
    if {"1", "0", "2"} <= set(by_name):
        vals = (by_name["1"], by_name["0"], by_name["2"])
    elif len(outcomes) == 3:  # adı doğrulanmış 'Maç Sonucu' marketinde sıralı (1, 0, 2) varsay
        vals = tuple(o.get("odd") for o in outcomes)
    else:
        return None
    try:
        return tuple(float(v) for v in vals)  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def validate_1x2(h: float, d: float, a: float) -> str | None:
    """Geçerliyse None, değilse reddetme nedeni."""
    for v in (h, d, a):
        if not (1.01 <= v <= 200):
            return "oran aralık dışı"
    margin = 1 / h + 1 / d + 1 / a
    if not (MIN_MARGIN <= margin <= MAX_MARGIN):
        return f"marj şüpheli ({margin:.3f})"
    return None


def parse_events(events_payload, config_payload, comps_payload=None,
                 now: datetime | None = None) -> Snapshot:
    now = now or datetime.now(timezone.utc)
    events = (_data(events_payload) or {}).get("events", []) if events_payload else []
    config = _data(config_payload) if config_payload else None
    keys = _result_market_keys(config)
    comps = {}
    for c in (_data(comps_payload) or []) if comps_payload else []:
        try:
            comps[c["i"]] = c["n"]
        except (KeyError, TypeError):
            pass

    meta_all = (config or {}).get("m", {}) if isinstance(config, dict) else {}
    mrows = []
    rows, rejected, notes = [], 0, []
    if not keys:
        notes.append("'Maç Sonucu' market kodu config'te bulunamadı; hiçbir oran güvenle ayrıştırılamaz.")
    for ev in events:
        start = _event_time(ev.get("d"))
        if start is None or start <= now:
            continue  # başlamış/tarihi bilinmeyen maç
        for m in ev.get("m", []) or []:
            key = f"{m.get('t')}_{m.get('st')}"
            meta = meta_all.get(key)
            outs = m.get("o", []) or []
            try:
                vals = [float(o.get("odd")) for o in outs]
            except (TypeError, ValueError):
                continue
            if not vals or min(vals) < 1.0:
                continue
            marg = sum(1 / v for v in vals)
            if not (0.98 <= marg <= 2.8):
                continue  # kapsamlı olmayan / bozuk grup
            nm = meta.get("n") if isinstance(meta, dict) else None
            if not nm:
                continue
            for o, v in zip(outs, vals):
                mrows.append({"event_id": ev.get("i"), "mkey": key, "mname": nm, "sov": m.get("sov"),
                              "outcome": str(o.get("n")), "odd": v, "margin": marg})
        odds = None
        for m in ev.get("m", []) or []:
            if f"{m.get('t')}_{m.get('st')}" in keys and m.get("sov") is None:
                odds = _outcomes_1x2(m.get("o", []))
                if odds:
                    break
        if odds is None:
            continue
        reason = validate_1x2(*odds)
        if reason:
            rejected += 1
            notes.append(f"reddedildi: {ev.get('hn')} - {ev.get('an')} ({reason})")
            continue
        rows.append({
            "event_id": ev.get("i"), "home": ev.get("hn"), "away": ev.get("an"),
            "start_utc": pd.Timestamp(start).tz_convert("UTC").tz_localize(None),
            "competition": comps.get(ev.get("ci"), ""),
            "iddaa_h": odds[0], "iddaa_d": odds[1], "iddaa_a": odds[2],
            "iddaa_margin": 1 / odds[0] + 1 / odds[1] + 1 / odds[2],
        })
    df = pd.DataFrame(rows, columns=["event_id", "home", "away", "start_utc", "competition",
                                     "iddaa_h", "iddaa_d", "iddaa_a", "iddaa_margin"])
    mk = pd.DataFrame(mrows, columns=["event_id", "mkey", "mname", "sov", "outcome", "odd", "margin"])
    return Snapshot(fetched_at=now, events=df, n_events=len(events), n_rejected=rejected, notes=notes[:20],
                    markets=mk)


# --------------------------------------------------------------- çekim
def fetch_snapshot(st: int = 1) -> Snapshot:
    """Canlı çekim (futbol st=1). Hata olursa error dolu, events boş bir Snapshot döner."""
    now = datetime.now(timezone.utc)
    try:
        ev = _get_json("events", {"st": st, "type": 0, "version": 0})
        cfg = _get_json("get_market_config")
        try:
            comps = _get_json("competitions")
        except Exception:
            comps = None
        snap = parse_events(ev, cfg, comps, now)
        if snap.n_events == 0:
            snap.error = "iddaa bülteni boş döndü"
        elif snap.events.empty:
            snap.error = "iddaa bülteninden geçerli 1X2 oranı çıkarılamadı"
        return snap
    except Exception as exc:  # ağ / engel / format
        return Snapshot(fetched_at=now, events=pd.DataFrame(), error=f"{type(exc).__name__}: {exc}")


def get_snapshot(force: bool = False) -> Snapshot:
    """Önbellekli erişim. Çekim başarısızsa ve eski veri MAX_STALE_SECONDS içindeyse eskisi
    (yaşıyla birlikte) döner; değilse hata."""
    with _lock:
        fresh = _cache["snap"] is not None and time.time() - _cache["t"] < TTL_SECONDS
        if fresh and not force:
            return _cache["snap"]
        snap = fetch_snapshot()
        if snap.ok:
            _cache.update(t=time.time(), snap=snap)
            return snap
        old = _cache["snap"]
        if old is not None and old.ok and old.age_seconds <= MAX_STALE_SECONDS:
            old.notes.append(f"yenileme başarısız ({snap.error}); {old.age_seconds / 60:.0f} dk önceki veri")
            return old
        return snap


# ---------------------------------------------------- fikstür eşleştirme
def match_fixtures(fixtures: pd.DataFrame, snap: Snapshot, max_hours: float = 36.0) -> pd.DataFrame:
    """fixtures: league, date, home, away. Her fikstüre en iyi iddaa maçını (ev+deplasman adı
    benzerliği >= eşik ve tarih farkı <= max_hours) atar; bir iddaa maçı yalnızca bir fikstüre gider.
    Döner: fixtures ile aynı sırada iddaa_* kolonları (eşleşmeyenlerde NaN)."""
    cols = ["iddaa_h", "iddaa_d", "iddaa_a", "iddaa_margin", "iddaa_event_id", "iddaa_start_utc", "match_score",
            "iddaa_home", "iddaa_away"]
    out = pd.DataFrame(index=fixtures.index, columns=cols, dtype=object)
    if snap.events.empty or fixtures.empty:
        return out
    ev = snap.events.reset_index(drop=True)
    cands = []
    for fi, f in fixtures.iterrows():
        fd = pd.Timestamp(f["date"])
        near = ev[(ev["start_utc"] - fd).abs() <= pd.Timedelta(hours=max_hours + 12)]
        for ei, e in near.iterrows():
            sh = name_score(f["home"], e["home"])
            sa = name_score(f["away"], e["away"])
            if sh >= MATCH_THRESHOLD and sa >= MATCH_THRESHOLD:
                cands.append((sh + sa, fi, ei))
    used_f, used_e = set(), set()
    for score, fi, ei in sorted(cands, reverse=True):
        if fi in used_f or ei in used_e:
            continue
        used_f.add(fi)
        used_e.add(ei)
        e = ev.loc[ei]
        out.loc[fi, cols] = [e["iddaa_h"], e["iddaa_d"], e["iddaa_a"], e["iddaa_margin"],
                             e["event_id"], e["start_utc"], score / 2,
                             e["home"], e["away"]]
    return out


# ------------------------------------------------- tahmine iddaa oranı ekle
def attach_iddaa(pred: pd.DataFrame, snap: Snapshot, min_edge: float = 0.03,
                 kelly_frac: float = 0.25, kelly_cap: float = 0.05) -> pd.DataFrame:
    """pred (predict_fixtures çıktısı) üstüne iddaa oranı ve iddaa'ya göre edge ekler.
    Olasılık: Stack satırlarında s_*, yoksa p_*. Eşleşmeyen maçta iddaa kolonları NaN kalır."""
    import numpy as np
    from . import market

    out = pred.copy()
    m = match_fixtures(out[["league", "date", "home", "away"]], snap)
    for c in ["iddaa_h", "iddaa_d", "iddaa_a", "iddaa_margin", "match_score"]:
        out[c] = pd.to_numeric(m[c], errors="coerce")
    out["iddaa_start_utc"] = pd.to_datetime(m["iddaa_start_utc"], errors="coerce")
    out["iddaa_home"], out["iddaa_away"] = m["iddaa_home"], m["iddaa_away"]
    out["iddaa_event_id"] = m["iddaa_event_id"]
    out["iddaa_pick"] = None
    out["iddaa_odds"] = np.nan
    out["iddaa_edge"] = np.nan
    out["iddaa_kelly"] = np.nan
    out["iddaa_value"] = False
    stack = out.get("model_kullanilan", pd.Series("", index=out.index)) == "Stack"
    for i in out.index[out["iddaa_h"].notna()]:
        if stack.loc[i] and pd.notna(out.at[i, "s_h"]):
            p = np.array([out.at[i, "s_h"], out.at[i, "s_d"], out.at[i, "s_a"]], dtype=float)
        else:
            p = np.array([out.at[i, "p_h"], out.at[i, "p_d"], out.at[i, "p_a"]], dtype=float)
        o = np.array([out.at[i, "iddaa_h"], out.at[i, "iddaa_d"], out.at[i, "iddaa_a"]], dtype=float)
        ev = p * o - 1
        k = int(ev.argmax())
        out.at[i, "iddaa_pick"] = "HDA"[k]
        out.at[i, "iddaa_odds"] = o[k]
        out.at[i, "iddaa_edge"] = ev[k]
        out.at[i, "iddaa_kelly"] = float(market.kelly_fraction(p[k], o[k], kelly_frac, kelly_cap))
        out.at[i, "iddaa_value"] = bool(ev[k] >= min_edge)
    return out


# ------------------------------------------- iddaa bülteninden lig fikstürü
def iddaa_fixtures(snap: Snapshot, matches: pd.DataFrame, days: float = 4.0, min_score: float = 0.85) -> pd.DataFrame:
    """football-data'nın fikstür dosyası geç güncellenir (çoğu zaman Cuma öğleden sonra, bazen hiç).
    Bu yüzden iddaa bültenindeki her maçı bizim liglerimizin takımlarıyla eşleştirip fikstür üretir:
    iki takım da AYNI ligin son sezon takımlarıyla >= min_score benzerlikte eşleşmeli (yanlış eşleşmeye karşı).
    Oranlar iddaa'nınkidir (piyasa çapası olarak kullanılır, kaynak 'iddaa')."""
    from datetime import datetime, timezone
    cols = ["league", "date", "home", "away", "odds_h", "odds_d", "odds_a", "book_open", "iddaa_start_utc"]
    if not snap.ok or snap.events.empty or matches.empty:
        return pd.DataFrame(columns=cols)
    now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    ev = snap.events[(snap.events["start_utc"] > now) & (snap.events["start_utc"] < now + pd.Timedelta(days=days))]
    if "competition" in ev.columns:
        ev = ev[~ev["competition"].fillna("").str.contains("UEFA")]
    recent = matches[matches["date"] >= now - pd.Timedelta(days=400)]
    teams = {lg: sorted(set(g["home"]) | set(g["away"])) for lg, g in recent.groupby("league") if lg != "CL"}
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def best(name: str, lg: str):
        sc = [(name_score(name, t), t) for t in teams[lg]]
        sc.sort(reverse=True)
        if not sc or sc[0][0] < min_score:
            return None
        if len(sc) > 1 and sc[1][0] >= min_score and sc[1][0] >= sc[0][0] - 0.02:
            return None  # iki aday neredeyse eşit: belirsiz, atla
        return sc[0]
    rows = []
    for e in ev.itertuples():
        found = []
        for lg in teams:
            h, a = best(e.home, lg), best(e.away, lg)
            if h and a and h[1] != a[1]:
                found.append((h[0] + a[0], lg, h[1], a[1]))
        if len(found) != 1:  # hiç yoksa ya da birden fazla ligde eşleşiyorsa (belirsiz) atla
            continue
        _, lg, hn, an = found[0]
        rows.append({"league": lg, "date": e.start_utc.normalize(), "home": hn, "away": an,
                     "odds_h": e.iddaa_h, "odds_d": e.iddaa_d, "odds_a": e.iddaa_a, "book_open": "iddaa",
                     "iddaa_start_utc": e.start_utc})
    return pd.DataFrame(rows, columns=cols)
