"""Avrupa kupaları (ve iç lig modelinin kapsamadığı maçlar) için ClubElo tabanlı model.

ClubElo, tüm Avrupa kulüplerine ortak ölçekte güç puanı verir (liglerarası karşılaştırılabilir).
Elo farkı -> 1X2 dönüşümü iç lig maçlarıyla KALİBRE edilir (hfa, ölçek, beraberlik payı) ve
piyasa (iddaa, marjı atılmış) ile karıştırılır; karışım ağırlığı da iç ligde holdout'ta seçilir.
Bu model Şampiyonlar Ligi'nde geçmiş veriyle test edilemez; paper-trading defteri ile izlenir.
"""
from __future__ import annotations

import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import timedelta
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from . import market
from .config import DATA_DIR
from .names import canon, norm

CLUBELO = "http://api.clubelo.com"
PARAMS_PATH = DATA_DIR / "elo_params.json"

# football-data / iddaa kısaltmaları -> ClubElo adı (boşluksuz, küçük harf)
MANUAL = {"ath madrid": "atletico", "ath bilbao": "athletic", "m gladbach": "gladbach", "nott m forest": "forest",
          "man united": "manunited", "man city": "mancity", "ein frankfurt": "frankfurt", "paris sg": "psg",
          "buyuksehyr": "basaksehir", "sociedad": "sociedad", "bayern munich": "bayern", "spurs": "tottenham"}


@dataclass
class EloParams:
    scale: float = 1.0     # Elo farkı çarpanı
    hfa: float = 75.0      # ev sahibi avantajı (Elo puanı)
    nu: float = 0.70       # beraberlik ağırlığı
    shrink: float = 0.5    # piyasa ağırlığı (0 = saf Elo)

    def save(self, path=PARAMS_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path=PARAMS_PATH):
        try:
            return cls(**json.loads(path.read_text()))
        except Exception:
            return cls()


def elo_probs(dr, p: EloParams) -> np.ndarray:
    """dr = Elo_ev - Elo_dep (dizi). Döner (n,3): H,D,A."""
    dr = np.atleast_1d(np.asarray(dr, float))
    s = (dr + p.hfa) * np.log(10) / 800.0 * p.scale
    h, a, d = np.exp(s), np.exp(-s), np.full_like(s, p.nu)
    z = h + a + d
    return np.column_stack([h / z, d / z, a / z])


# ------------------------------------------------------------ ClubElo erişimi
def fetch_ratings(date, timeout: int = 12) -> pd.DataFrame:
    last = None
    for base in ("https://api.clubelo.com", "http://api.clubelo.com"):
        try:
            req = urllib.request.Request(f"{base}/{pd.Timestamp(date):%Y-%m-%d}",
                                         headers={"User-Agent": "tahmin-ekosistemi"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                df = pd.read_csv(io.StringIO(r.read().decode("utf-8")))
            df = df.rename(columns=lambda c: c.strip())
            return df[["Club", "Country", "Elo"]].dropna()
        except Exception as exc:
            last = exc
    raise last  # type: ignore[misc]


MIRROR = "https://github.com/tonyelhabr/club-rankings/releases/download/club-rankings/clubelo-club-rankings.csv"
MIRROR_TAIL = 700_000  # dosyanın son ~700 KB'ı en son tarihin tüm kulüplerini içerir


def fetch_mirror_ratings(timeout: int = 60) -> pd.DataFrame:
    """ClubElo kapalıyken: ClubElo'yu günlük kopyalayan GitHub yansısının SON tarihli ratingleri.

    Dosya ~50 MB; akıtarak okunur, yalnızca son parça tutulur. Sonuç .attrs içinde 'age_days' (yansının
    son tarihi bugünden kaç gün eski) taşır — bayat veri modelde daha az ağırlık alır.
    """
    req = urllib.request.Request(MIRROR, headers={"User-Agent": "tahmin-ekosistemi"})
    tail = b""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            tail = (tail + chunk)[-MIRROR_TAIL:]
    text = tail.decode("utf-8", "ignore")
    body = text.split("\n", 1)[1] if "\n" in text else text  # ilk satır kesik olabilir
    df = pd.read_csv(io.StringIO(body), header=None, on_bad_lines="skip",
                     names=["Rank", "Club", "Country", "Level", "Elo", "From", "To", "date", "updated_at"])
    df = df.dropna(subset=["Club", "Elo", "date"])
    df["Elo"] = pd.to_numeric(df["Elo"], errors="coerce")
    df = df.dropna(subset=["Elo"])
    last = df["date"].max()
    out = df[df["date"] == last][["Club", "Country", "Elo"]].reset_index(drop=True)
    out.attrs["age_days"] = int((pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timestamp(last)).days)
    out.attrs["source"] = f"yansı {last}"
    return out


def _squash(s: str) -> str:
    return s.replace(" ", "")


class Index:
    """ClubElo kulüp adı eşleştirici."""

    def __init__(self, ratings: pd.DataFrame):
        self.names = list(ratings["Club"])
        self.elo = dict(zip(ratings["Club"], ratings["Elo"].astype(float)))
        self.keys = {_squash(norm(c)): c for c in self.names}

    def find(self, name: str):
        """(ClubElo adı, elo) veya None. Belirsizse None (yanlış eşleşmeden kaçınır)."""
        n = norm(name)
        tries = [_squash(n)]
        if n in MANUAL:
            tries.insert(0, MANUAL[n])
        c = canon(name)
        if c in MANUAL:
            tries.insert(0, MANUAL[c])
        tries.append(_squash(c))
        for t in tries:
            if t in self.keys:
                club = self.keys[t]
                return club, self.elo[club]
        t = tries[0]
        cands = []
        for k, club in self.keys.items():
            if len(k) >= 5 and len(t) >= 5 and (k in t or t in k):
                cands.append((SequenceMatcher(None, k, t).ratio() + 0.3, club))
            else:
                r = SequenceMatcher(None, k, t).ratio()
                if r >= 0.88:
                    cands.append((r, club))
        if not cands:
            return None
        cands.sort(reverse=True)
        if len(cands) > 1 and cands[0][0] - cands[1][0] < 0.05:
            return None
        return cands[0][1], self.elo[cands[0][1]]


# --------------------------------------------------------------- kalibrasyon
def _snapshots(dates, workers: int = 6) -> dict:
    out = {}

    def one(d):
        try:
            return d, fetch_ratings(d)
        except Exception:
            return d, None

    with ThreadPoolExecutor(workers) as ex:
        for d, df in ex.map(one, dates):
            if df is not None:
                out[d] = df
    return out


def fit_params(matches: pd.DataFrame, n_seasons_days: int = 730, step_days: int = 30, log=print) -> EloParams:
    """Elo->1X2 dönüşümünü iç lig maçlarında (ilk %70 eğitim) öğrenir, son %30'da piyasayla kıyaslar."""
    from scipy.optimize import minimize

    m = matches[matches["res"].isin(list("HDA"))].dropna(subset=["odds_h", "odds_d", "odds_a"]).copy()
    end = m["date"].max()
    m = m[m["date"] >= end - pd.Timedelta(days=n_seasons_days)]
    try:  # ClubElo ulaşılabilir mi? Değilse 26 indirmeyi boşuna bekleme
        fetch_ratings(end)
    except Exception as exc:
        log(f"[elo] ClubElo'ya ulaşılamıyor ({type(exc).__name__}); varsayılan parametreler.")
        return EloParams()
    dates = list(pd.date_range(m["date"].min() - pd.Timedelta(days=step_days), end, freq=f"{step_days}D"))
    log(f"[elo] {len(dates)} ClubElo anlık görüntüsü indiriliyor...")
    snaps = _snapshots(dates)
    if len(snaps) < 3:
        log(f"[elo] yeterli ClubElo verisi yok ({len(snaps)}); varsayılan parametreler.")
        return EloParams()
    sd = sorted(snaps)
    idx = {d: Index(snaps[d]) for d in sd}
    ei, ea, keep = [], [], []
    cache = {}
    for r in m.itertuples():
        d = max([x for x in sd if x <= r.date], default=None)
        if d is None:
            continue
        keyh, keya = (d, r.home), (d, r.away)
        for k in (keyh, keya):
            if k not in cache:
                cache[k] = idx[d].find(k[1])
        fh, fa = cache[keyh], cache[keya]
        if fh and fa:
            ei.append(fh[1]); ea.append(fa[1]); keep.append(r.Index)
    if len(keep) < 500:
        log(f"[elo] eşleşen maç az ({len(keep)}); varsayılan parametreler.")
        return EloParams()
    k = m.loc[keep].copy()
    k["dr"] = np.array(ei) - np.array(ea)
    k = k.sort_values("date")
    y = k["res"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    odds = k[["odds_h", "odds_d", "odds_a"]].to_numpy(float)
    M = np.array([market.devig(o, "power") for o in odds])
    n_tr = int(len(k) * 0.7)
    dr = k["dr"].to_numpy()
    cov = len(keep) / len(m)
    log(f"[elo] kalibrasyon: {len(k)} maç (eşleşme oranı %{cov * 100:.0f}), eğitim {n_tr}, test {len(k) - n_tr}")

    def ll(P, yy):
        return float(-np.log(np.clip(P[np.arange(len(yy)), yy], 1e-9, 1)).mean())

    def obj(x):
        P = elo_probs(dr[:n_tr], EloParams(scale=x[0], hfa=x[1], nu=x[2]))
        return ll(P, y[:n_tr])

    res = minimize(obj, [1.0, 75.0, 0.7], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-6})
    pr = EloParams(scale=float(res.x[0]), hfa=float(res.x[1]), nu=float(res.x[2]))
    Pte = elo_probs(dr[n_tr:], pr)
    yte, Mte = y[n_tr:], M[n_tr:]
    best_w, best = 1.0, 1e9
    for w in np.linspace(0, 1, 21):
        v = ll((1 - w) * Pte + w * Mte, yte)
        if v < best:
            best, best_w = v, float(w)
    log(f"[elo] test log-loss: Elo {ll(Pte, yte):.4f} | piyasa {ll(Mte, yte):.4f} | en iyi karışım "
        f"(piyasa ağırlığı {best_w:.2f}) {best:.4f} | parametreler scale={pr.scale:.3f} hfa={pr.hfa:.1f} nu={pr.nu:.3f}")
    # piyasa ağırlığı en az 0.4: Elo'nun piyasayı geçtiği kanıtlanmadan ona çok güvenme
    pr.shrink = float(max(best_w, 0.4))
    return pr


# ------------------------------------------------------------ UEFA tahmini
def is_uefa_comp(name: str) -> bool:
    n = norm(name or "")
    return "uefa" in n and not any(x in n for x in ("genclik", "kadin", "u19", "u21", "u17", "super kupa"))


def uefa_predictions(snap, ratings: pd.DataFrame, params: EloParams, min_edge: float = 0.05,
                     kelly_frac: float = 0.25, kelly_cap: float = 0.05) -> pd.DataFrame:
    """iddaa bülteninden UEFA kupası maçlarını alır, Elo+piyasa olasılığı ve iddaa'ya göre edge üretir."""
    cols = ["league", "date", "home", "away", "p_h", "p_d", "p_a", "m_h", "m_d", "m_a", "model_kullanilan",
            "bilinen_takim", "iddaa_h", "iddaa_d", "iddaa_a", "iddaa_start_utc", "iddaa_home", "iddaa_away",
            "match_score", "iddaa_pick", "iddaa_odds", "iddaa_edge", "iddaa_kelly", "iddaa_value", "elo_h", "elo_a"]
    ev = snap.events
    if ev.empty:
        return pd.DataFrame(columns=cols)
    ev = ev[ev["competition"].map(is_uefa_comp)]
    idx = Index(ratings)
    age = ratings.attrs.get("age_days", 0)
    stale = age > 45  # bayat Elo: piyasaya daha çok yaslan
    shrink = max(params.shrink, 0.8) if stale else params.shrink
    label = "Elo(bayat)+piyasa" if stale else "Elo+piyasa"
    rows = []
    for e in ev.itertuples():
        fh, fa = idx.find(e.home), idx.find(e.away)
        if not (fh and fa):
            continue
        o = np.array([e.iddaa_h, e.iddaa_d, e.iddaa_a], float)
        pm = market.devig(o, "power")
        pe = elo_probs([fh[1] - fa[1]], params)[0]
        p = (1 - shrink) * pe + shrink * pm
        p = market.clamp_to_anchor(p, pm)  # testsiz model piyasadan en fazla 5 puan ayrılır
        evv = p * o - 1
        k = int(evv.argmax())
        rows.append({
            "league": "UEFA", "date": pd.Timestamp(e.start_utc).normalize(), "home": e.home, "away": e.away,
            "p_h": p[0], "p_d": p[1], "p_a": p[2], "m_h": pm[0], "m_d": pm[1], "m_a": pm[2],
            "model_kullanilan": label, "bilinen_takim": True,
            "iddaa_h": o[0], "iddaa_d": o[1], "iddaa_a": o[2], "iddaa_start_utc": e.start_utc,
            "iddaa_home": e.home, "iddaa_away": e.away, "match_score": 1.0,
            "iddaa_pick": "HDA"[k], "iddaa_odds": o[k], "iddaa_edge": evv[k],
            "iddaa_kelly": float(market.kelly_fraction(p[k], o[k], kelly_frac, kelly_cap)),
            "iddaa_value": bool(evv[k] >= min_edge), "elo_h": fh[1], "elo_a": fa[1]})
    return pd.DataFrame(rows, columns=cols)


_rcache: dict = {"t": None, "df": None}


def current_ratings(max_age_hours: float = 6.0) -> pd.DataFrame:
    import time
    if _rcache["df"] is not None and time.time() - _rcache["t"] < max_age_hours * 3600:
        return _rcache["df"]
    try:
        df = fetch_ratings(pd.Timestamp.now("UTC").tz_localize(None).normalize())
        df.attrs["age_days"] = 0
    except Exception as exc:
        print(f"[elo] ClubElo erişilemedi ({type(exc).__name__}); GitHub yansısı deneniyor")
        df = fetch_mirror_ratings()
        print(f"[elo] yansı kullanıldı: {len(df)} kulüp, {df.attrs['source']} ({df.attrs['age_days']} gün eski)")
    _rcache.update(t=time.time(), df=df)
    return df
