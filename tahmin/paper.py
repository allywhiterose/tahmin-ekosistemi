"""Paper trading defteri: sistem, kullanıcı oynasın oynamasın, her gün kendi tahminlerini ve
kuponunu KAYDEDER; maç bitince sonuçlandırır; piyasayla karşılaştırır.

Dürüstlük kuralları (geriye dönük kandırmayı önler):
  * Bir maçın kaydı yalnızca maç başlamadan önce yazılır/güncellenir; başladıktan sonra donar.
  * Kupona giren bacaklar (oran, seçim) kupon oluştuğu anda kilitlenir.
  * Hiçbir kayıt sonuç bilindikten sonra değiştirilmez.

Kalıcılık: Render ücretsiz diski her uyanışta sıfırlanır. LEDGER_GH_TOKEN ortam değişkeni varsa defter
GitHub deposunda 'ledger' dalındaki ledger/ledger.csv dosyasında saklanır (main'e değil: yoksa her
kayıt Render'da yeni deploy tetikler). Yoksa yerel dosya (LEDGER_PATH) kullanılır ve kalıcı DEĞİLDİR.
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import coupon as coupon_mod
from .config import DATA_DIR

REPO = os.environ.get("LEDGER_GH_REPO", "allywhiterose/tahmin-ekosistemi")
BRANCH = "ledger"
GH_FILE = "ledger/ledger.csv"
LEDGER_PATH = Path(os.environ.get("LEDGER_PATH", DATA_DIR / "ledger.csv"))

COLS = ["key", "league", "date", "home", "away", "recorded_at", "model",
        "p_h", "p_d", "p_a", "m_h", "m_d", "m_a",
        "iddaa_h", "iddaa_d", "iddaa_a", "iddaa_start_utc",
        "pick", "pick_odds", "pick_p", "edge", "value", "coupon_id",
        "result", "close_h", "close_d", "close_a"]

_state = {"sha": None, "persistent": False, "note": ""}


# ------------------------------------------------------------- depolama
def _gh(method: str, path: str, body: dict | None = None):
    token = os.environ.get("LEDGER_GH_TOKEN")
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "User-Agent": "tahmin-ekosistemi", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def _ensure_branch() -> None:
    try:
        _gh("GET", f"git/ref/heads/{BRANCH}")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        main = _gh("GET", "git/ref/heads/main")["object"]["sha"]
        _gh("POST", "git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": main})


def load_ledger() -> pd.DataFrame:
    if os.environ.get("LEDGER_GH_TOKEN"):
        try:
            _ensure_branch()
            try:
                j = _gh("GET", f"contents/{GH_FILE}?ref={BRANCH}")
                _state.update(sha=j["sha"], persistent=True, note="GitHub 'ledger' dalı")
                return pd.read_csv(io.StringIO(base64.b64decode(j["content"]).decode()), dtype={"coupon_id": str, "result": object})
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                _state.update(sha=None, persistent=True, note="GitHub 'ledger' dalı (yeni dosya)")
                return pd.DataFrame(columns=COLS)
        except Exception as exc:
            _state.update(persistent=False, note=f"GitHub okunamadı: {exc}")
            return pd.DataFrame(columns=COLS)
    _state.update(persistent=False, note="YEREL dosya — Render'da kalıcı DEĞİL (LEDGER_GH_TOKEN yok)")
    if LEDGER_PATH.exists():
        return pd.read_csv(LEDGER_PATH, dtype={"coupon_id": str, "result": object})
    return pd.DataFrame(columns=COLS)


def save_ledger(df: pd.DataFrame) -> None:
    df = df[COLS]
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LEDGER_PATH, index=False)
    if _state["persistent"]:
        body = {"message": f"ledger {datetime.now(timezone.utc):%Y-%m-%d %H:%M}Z", "branch": BRANCH,
                "content": base64.b64encode(df.to_csv(index=False).encode()).decode()}
        if _state["sha"]:
            body["sha"] = _state["sha"]
        try:
            try:
                res = _gh("PUT", f"contents/{GH_FILE}", body)
            except urllib.error.HTTPError as e:  # sha eskimiş -> bir kez tazele
                if e.code not in (409, 422):
                    raise
                body["sha"] = _gh("GET", f"contents/{GH_FILE}?ref={BRANCH}")["sha"]
                res = _gh("PUT", f"contents/{GH_FILE}", body)
            _state["sha"] = res["content"]["sha"]
            _state["note"] = "GitHub 'ledger' dalı (yazma tamam)"
        except Exception as exc:
            code = getattr(exc, "code", "")
            print(f"[ledger] GitHub'a YAZILAMADI ({type(exc).__name__} {code}). "
                  "Anahtarın 'Contents: Read and write' izni var mı? Kayıt kalıcı olmadı.")
            _state.update(persistent=False, note=f"GitHub yazma HATASI ({code}) — kayıt kalıcı değil")


# ------------------------------------------------------------- kayıt
def make_key(league, date, home, away) -> str:
    return f"{league}|{pd.Timestamp(date):%Y-%m-%d}|{home}|{away}"


def _recordable(date, start_utc, now: pd.Timestamp) -> bool:
    if pd.notna(start_utc):
        return now < pd.Timestamp(start_utc) - pd.Timedelta(minutes=15)
    return pd.Timestamp(date).normalize() > now.normalize()


def record(ledger: pd.DataFrame, pred: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """pred: predict_fixtures çıktısı (+ varsa attach_iddaa kolonları). Maç başlamadan önceki
    satırları ekler/günceller; kupona girmiş satırlara dokunmaz."""
    now_ts = pd.Timestamp(now or datetime.now(timezone.utc)).tz_localize(None) if (
        now is None or getattr(now, "tzinfo", None) is None) else pd.Timestamp(now).tz_convert("UTC").tz_localize(None)
    led = ledger.copy()
    led["coupon_id"] = led["coupon_id"].astype("object")
    idx = {k: i for i, k in enumerate(led["key"])}
    new_rows = []
    for r in pred.to_dict("records"):
        start = r.get("iddaa_start_utc")
        if not _recordable(r["date"], start, now_ts):
            continue
        key = make_key(r["league"], r["date"], r["home"], r["away"])
        stack = r.get("model_kullanilan") == "Stack" and pd.notna(r.get("s_h"))
        p = [r["s_h"], r["s_d"], r["s_a"]] if stack else [r["p_h"], r["p_d"], r["p_a"]]
        row = {"key": key, "league": r["league"], "date": f"{pd.Timestamp(r['date']):%Y-%m-%d}",
               "home": r["home"], "away": r["away"], "recorded_at": f"{now_ts:%Y-%m-%d %H:%M}",
               "model": "Stack" if stack else "Dixon-Coles",
               "p_h": p[0], "p_d": p[1], "p_a": p[2],
               "m_h": r.get("m_h"), "m_d": r.get("m_d"), "m_a": r.get("m_a"),
               "iddaa_h": r.get("iddaa_h"), "iddaa_d": r.get("iddaa_d"), "iddaa_a": r.get("iddaa_a"),
               "iddaa_start_utc": f"{pd.Timestamp(start):%Y-%m-%d %H:%M}" if pd.notna(start) else None,
               "pick": r.get("iddaa_pick") if pd.notna(r.get("iddaa_pick")) else None,
               "pick_odds": r.get("iddaa_odds"), "edge": r.get("iddaa_edge"),
               "value": bool(r.get("iddaa_value", False)) if pd.notna(r.get("iddaa_edge")) else False}
        row["pick_p"] = (p["HDA".index(row["pick"])] if row["pick"] else None)
        if key in idx:
            i = idx[key]
            if isinstance(led.at[i, "coupon_id"], str) and led.at[i, "coupon_id"]:
                continue  # kupondaki bacak kilitli
            if pd.notna(led.at[i, "result"]):
                continue
            for c, v in row.items():
                led.at[i, c] = v
        else:
            new_rows.append(row)
    if new_rows:
        led = pd.concat([led, pd.DataFrame(new_rows)], ignore_index=True) if not led.empty else pd.DataFrame(new_rows)
    for c in COLS:
        if c not in led.columns:
            led[c] = None
    return led[COLS]


def make_daily_coupon(ledger: pd.DataFrame, pred: pd.DataFrame, today: str, max_legs: int = 2,
                      min_edge: float = 0.03, now: datetime | None = None) -> tuple[pd.DataFrame, dict | None]:
    """Bugün için henüz kupon yoksa value bacaklardan kupon kurar ve bacakları kilitler."""
    led = ledger.copy()
    if (led["coupon_id"].astype(str) == today).any():
        return led, None
    taken = set(led.loc[led["coupon_id"].notna() & (led["coupon_id"].astype(str) != ""), "key"])
    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now("UTC").tz_localize(None)
    ok = pred.apply(lambda r: _recordable(r["date"], r.get("iddaa_start_utc"), now_ts), axis=1) if not pred.empty else []
    cand = pred[ok] if len(pred) else pred
    cand = cand[~cand.apply(lambda r: make_key(r["league"], r["date"], r["home"], r["away"]) in taken, axis=1)] \
        if len(cand) else cand
    c = coupon_mod.build_coupon(cand, max_legs, min_edge)
    if c["n"] == 0:
        return led, None
    for r in c["legs"].itertuples():
        key = make_key(r.league, r.date, r.home, r.away)
        led.loc[led["key"] == key, "coupon_id"] = today
    return led, c


# ------------------------------------------------------------ sonuçlandırma
def settle(ledger: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    led = ledger.copy()
    if "result" in led.columns:
        led["result"] = led["result"].astype(object)  # boş sütun float64 okunur; 'H/D/A' yazılabilsin
    if led.empty or matches.empty:
        return led
    m = matches[matches["res"].isin(list("HDA"))].copy()
    m["key"] = [make_key(a, b, c, d) for a, b, c, d in zip(m["league"], m["date"], m["home"], m["away"])]
    m = m.drop_duplicates("key").set_index("key")
    todo = led["result"].isna() & led["key"].isin(m.index)
    for i in led.index[todo]:
        row = m.loc[led.at[i, "key"]]
        led.at[i, "result"] = row["res"]
        for s, c in (("h", "close_h"), ("d", "close_d"), ("a", "close_a")):
            if c in m.columns and pd.notna(row.get(c)):
                led.at[i, c] = row[c]
    return _settle_uefa(led, matches)


def _settle_uefa(led: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """league="UEFA" kayıtları (iddaa adları, elo.py) <-> league="CL" sonuçları (UEFA adları, uefa.py).
    Tarih +-1 gün ve iki takım adı da eşleşmeli; belirsizse sonuçlanmaz (yanlış sonuçtan iyidir)."""
    from .names import name_score
    if "league" not in matches.columns:
        return led
    cl = matches[(matches["league"] == "CL") & matches["res"].isin(list("HDA"))]
    todo = led.index[led["result"].isna() & (led["league"] == "UEFA")]
    if cl.empty or len(todo) == 0:
        return led
    for i in todo:
        d = pd.Timestamp(led.at[i, "date"])
        for r in cl[(cl["date"] - d).abs() <= pd.Timedelta(days=1)].itertuples():
            if name_score(led.at[i, "home"], r.home) >= 0.85 and name_score(led.at[i, "away"], r.away) >= 0.85:
                led.at[i, "result"] = r.res
                break
    return led


# ----------------------------------------------------------------- karne
def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def report(ledger: pd.DataFrame) -> dict:
    """Sonuçlanmış kayıtlardan karne. Küçük örneklemde her şey şanstan ayırt edilemez; n her zaman döner."""
    out = {"n_total": len(ledger), "n_settled": 0}
    s = ledger[ledger["result"].isin(list("HDA"))].copy()
    out["n_settled"] = len(s)
    if s.empty:
        return out
    y = s["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    P = s[["p_h", "p_d", "p_a"]].to_numpy(float)
    out["model_hit"] = float((P.argmax(1) == y).mean())
    ok = s[["m_h", "m_d", "m_a"]].notna().all(axis=1).to_numpy()
    if ok.sum() >= 1:
        M = s.loc[ok, ["m_h", "m_d", "m_a"]].to_numpy(float)
        d = _ll(P[ok], y[ok]) - _ll(M, y[ok])
        out.update(n_cmp=int(ok.sum()), market_hit=float((M.argmax(1) == y[ok]).mean()),
                   model_hit_cmp=float((P[ok].argmax(1) == y[ok]).mean()),
                   ll_model=float(_ll(P[ok], y[ok]).mean()), ll_market=float(_ll(M, y[ok]).mean()),
                   ll_diff=float(d.mean()),
                   ll_diff_se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"))
    # value bahisleri (tek tek, 1 birim)
    v = s[(s["value"] == True) & s["pick"].notna()].copy()  # noqa: E712
    if len(v):
        win = (v["pick"].map({"H": "H", "D": "D", "A": "A"}) == v["result"]).to_numpy()
        ret = np.where(win, v["pick_odds"].astype(float) - 1, -1.0)
        out["value"] = {"n": len(v), "hit": float(win.mean()), "exp_hit": float(v["pick_p"].astype(float).mean()),
                        "avg_odds": float(v["pick_odds"].astype(float).mean()), "roi": float(ret.mean()),
                        "profit": float(ret.sum())}
        # kapanış (Pinnacle vb.) adil olasılığına göre CLV-benzeri beklenen değer
        cl = v[v[["close_h", "close_d", "close_a"]].notna().all(axis=1)]
        if len(cl):
            from . import market
            evs = []
            for r in cl.itertuples():
                pm = market.devig(np.array([r.close_h, r.close_d, r.close_a], float), "power")
                evs.append(pm["HDA".index(r.pick)] * float(r.pick_odds) - 1)
            out["value"]["close_ev"] = float(np.mean(evs))
            out["value"]["n_close"] = len(cl)
    if len(v):
        out["sim"] = bankroll_sim(v)
        out["gap"] = gap_table(v)
    # kuponlar
    cp = s[s["coupon_id"].notna() & (s["coupon_id"].astype(str) != "")]
    allc = ledger[ledger["coupon_id"].notna() & (ledger["coupon_id"].astype(str) != "")]
    rows = []
    for cid, g in allc.groupby(allc["coupon_id"].astype(str)):
        done = g["result"].isin(list("HDA")).all()
        odds = float(g["pick_odds"].astype(float).prod())
        won = bool(done and (g["pick"] == g["result"]).all())
        rows.append({"kupon": cid, "bacak": len(g), "oran": odds, "bitti": bool(done), "kazandi": won,
                     "p_beklenen": float(g["pick_p"].astype(float).prod())})
    cdf = pd.DataFrame(rows)
    if not cdf.empty:
        fin = cdf[cdf["bitti"]]
        out["coupons"] = cdf
        out["coupon_stats"] = {"n": len(cdf), "n_done": len(fin),
                               "won": int(fin["kazandi"].sum()) if len(fin) else 0,
                               "exp_won": float(fin["p_beklenen"].sum()) if len(fin) else 0.0,
                               "roi": float((np.where(fin["kazandi"], fin["oran"] - 1, -1.0)).mean())
                               if len(fin) else float("nan")}
    return out


def bankroll_sim(v: pd.DataFrame, start: float = 1000.0, frac: float = 0.25, cap: float = 0.05) -> dict:
    """Defterdeki value bahislerini tarih sırasıyla üç stake kuralıyla yeniden oynatır:
    sabit %1, sabit %2, çeyrek-Kelly (üst sınır %5). Bileşik büyür; bitiş kasası, ROI ve en büyük düşüş."""
    d = v.sort_values(["date", "key"]) if "date" in v.columns else v
    win = (d["pick"] == d["result"]).to_numpy()
    odds = d["pick_odds"].astype(float).to_numpy()
    prob = d["pick_p"].astype(float).to_numpy()
    res = {}
    for name in ("sabit %1", "sabit %2", "çeyrek-Kelly"):
        bank, peak, dd, staked = start, start, 0.0, 0.0
        for w, o, p in zip(win, odds, prob):
            if name == "sabit %1":
                f = 0.01
            elif name == "sabit %2":
                f = 0.02
            else:
                f = float(min(cap, max(0.0, frac * (p * o - 1) / (o - 1)))) if o > 1 else 0.0
            stake = bank * f
            staked += stake
            bank += stake * (o - 1) if w else -stake
            peak = max(peak, bank)
            dd = max(dd, (peak - bank) / peak)
        res[name] = {"son_kasa": bank, "getiri": bank / start - 1, "roi": (bank - start) / staked if staked else 0.0,
                     "max_dusus": dd}
    return res


def gap_table(v: pd.DataFrame) -> pd.DataFrame:
    """Model olasılığı ile piyasa olasılığı arasındaki fark büyüdükçe sonuçlar nasıl? (mlb-kalshi-bot dersi:
    model, piyasadan en çok ayrıldığı maçlarda kalibrasyonu bozuk çıkabilir.)"""
    m = v[["m_h", "m_d", "m_a"]].to_numpy(float)
    idx = v["pick"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    mk = m[np.arange(len(v)), idx]
    gap = v["pick_p"].astype(float).to_numpy() - mk
    win = (v["pick"] == v["result"]).to_numpy()
    ret = np.where(win, v["pick_odds"].astype(float).to_numpy() - 1, -1.0)
    ok = ~np.isnan(gap)
    bins = pd.cut(gap[ok], [-1, 0.02, 0.05, 1], labels=["<2 puan", "2-5 puan", ">5 puan"])
    df = pd.DataFrame({"fark": bins, "win": win[ok], "ret": ret[ok]})
    t = df.groupby("fark", observed=True).agg(n=("win", "size"), isabet=("win", "mean"), roi=("ret", "mean"))
    return t.reset_index()


def format_report(rep: dict) -> str:
    L = [f"Defter: {rep['n_total']} maç kaydı, {rep['n_settled']} sonuçlandı"]
    if rep["n_settled"] == 0:
        L.append("Henüz sonuçlanan maç yok; karne için en az birkaç hafta/yüzlerce maç gerekir.")
        return "\n".join(L)
    L.append(f"Model 1X2 isabeti: %{rep['model_hit'] * 100:.1f}")
    if "ll_model" in rep:
        se = rep["ll_diff_se"]
        L.append(f"Piyasayla karşılaştırma ({rep['n_cmp']} maç): isabet model %{rep['model_hit_cmp'] * 100:.1f} / "
                 f"piyasa %{rep['market_hit'] * 100:.1f}; log-loss model {rep['ll_model']:.4f} / piyasa "
                 f"{rep['ll_market']:.4f} (fark {rep['ll_diff']:+.4f} ± {se:.4f}; negatif = model iyi)")
    if "value" in rep:
        v = rep["value"]
        L.append(f"Value bahisleri: {v['n']} adet, isabet %{v['hit'] * 100:.0f} (beklenen %{v['exp_hit'] * 100:.0f}), "
                 f"ort. oran {v['avg_odds']:.2f}, ROI %{v['roi'] * 100:+.1f}"
                 + (f", kapanış-EV %{v['close_ev'] * 100:+.1f}" if "close_ev" in v else ""))
    if "sim" in rep:
        L.append("Kasa simülasyonu (1000 başlangıç): " + "; ".join(
            f"{k} {x['son_kasa']:.0f} (getiri %{x['getiri'] * 100:+.1f}, maks. düşüş %{x['max_dusus'] * 100:.0f})"
            for k, x in rep["sim"].items()))
    if "gap" in rep and len(rep["gap"]):
        L.append("Model-piyasa farkına göre: " + "; ".join(
            f"{r.fark}: {r.n} bahis, isabet %{r.isabet * 100:.0f}, ROI %{r.roi * 100:+.0f}" for r in rep["gap"].itertuples()))
    if "coupon_stats" in rep:
        c = rep["coupon_stats"]
        L.append(f"Kuponlar: {c['n']} kupon, {c['n_done']} bitti, {c['won']} tuttu (beklenen {c['exp_won']:.1f}), "
                 f"ROI %{c['roi'] * 100:+.1f}" if c["n_done"] else f"Kuponlar: {c['n']} kupon, henüz biten yok")
    return "\n".join(L)
