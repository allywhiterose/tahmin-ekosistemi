"""iddaa'daki TÜM futbol bahis türleri: ayrıştırma + modelle fiyatlama.

Tam maç marketleri (1X2, çifte şans, alt/üst, KG, tek/çift, toplam gol, handikap, takım alt/üst, kombinasyonlar)
Dixon-Coles skor matrisinden türetilir. Yarı marketleri (1. yarı sonucu, 1Y alt/üst, 1Y/MS, ...) maç gollerinin
yarılara bölündüğü varsayımıyla (ilk yarı payı f, bağımsız Poisson) YAKLAŞIK hesaplanır -> güven 'düşük'.
Korner vb. marketlerin modeli yok (None döner). Hiçbiri 1X2 dışında geçmişte test edilmedi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson

HALF_SHARE = 0.45   # gollerin ilk yarıya düşen payı (kabaca)
MAXG = 10

# mkey -> (ad, güven)
FT = "orta"
HT = "düşük"


def _grid(lam: float, mu: float, n: int = MAXG) -> np.ndarray:
    g = np.arange(n + 1)
    return np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))


def _res3(P: np.ndarray, h: float = 0.0) -> dict:
    i, j = np.indices(P.shape)
    d = i + h - j
    return {"1": P[d > 0].sum(), "0": P[d == 0].sum(), "2": P[d < 0].sum()}


def _tot(P):
    i, j = np.indices(P.shape)
    return i + j


def _line(L: float):
    return float(L)


def price_event(P_ft: np.ndarray, lam: float, mu: float, f: float = HALF_SHARE) -> dict:
    """Döner: {(mkey, sov, outcome_adı): (olasılık, güven)}. sov None veya sayı."""
    out: dict = {}
    i, j = np.indices(P_ft.shape)
    tot = i + j
    P1, P2 = _grid(lam * f, mu * f), _grid(lam * (1 - f), mu * (1 - f))

    def put(mk, sov, name, p, conf=FT):
        out[(mk, sov, name)] = (float(p), conf)

    # --- tam maç
    r = _res3(P_ft)
    for k, v in r.items():
        put("1_1", None, k, v)
    put("2_92", None, "1 ve 0", r["1"] + r["0"]); put("2_92", None, "1 ve 2", r["1"] + r["2"])
    put("2_92", None, "0 ve 2", r["0"] + r["2"])
    btts = (i >= 1) & (j >= 1)
    put("2_89", None, "Var", P_ft[btts].sum()); put("2_89", None, "Yok", P_ft[~btts].sum())
    put("2_91", None, "Tek", P_ft[tot % 2 == 1].sum()); put("2_91", None, "Çift", P_ft[tot % 2 == 0].sum())
    put("2_4", None, "0-1 gol", P_ft[tot <= 1].sum()); put("2_4", None, "2-3 gol", P_ft[(tot >= 2) & (tot <= 3)].sum())
    put("2_4", None, "4-5 gol", P_ft[(tot >= 4) & (tot <= 5)].sum()); put("2_4", None, "6+ gol", P_ft[tot >= 6].sum())

    def over_under(mk, sov_list, arr_fn, P=P_ft):
        for L in sov_list:
            a = arr_fn(P)
            put(mk, L, "Alt", P[a < L].sum(), FT if P is P_ft else HT)
            put(mk, L, "Üst", P[a > L].sum(), FT if P is P_ft else HT)

    lines = [x + 0.5 for x in range(0, 10)]
    over_under("2_101", lines, lambda P: _tot(P))
    over_under("2_603", lines, lambda P: np.indices(P.shape)[0])
    over_under("2_604", lines, lambda P: np.indices(P.shape)[1])
    over_under("2_60", lines[:5], lambda P: _tot(P), P1)
    over_under("2_722", lines[:4], lambda P: np.indices(P.shape)[0], P1)
    over_under("2_723", lines[:4], lambda P: np.indices(P.shape)[1], P1)
    for h in range(-4, 5):  # handikaplı MS
        for k, v in _res3(P_ft, h).items():
            put("2_100", float(h), k, v)
    # kombinasyonlar
    for L in lines[:6]:
        for rk, rv in (("1", i > j), ("0", i == j), ("2", i < j)):
            put("2_7", L, f"{rk} ve Alt", P_ft[rv & (tot < L)].sum())
            put("2_7", L, f"{rk} ve Üst", P_ft[rv & (tot > L)].sum())
        for tn, tm in (("Alt", tot < L), ("Üst", tot > L)):
            put("2_700", L, f"{tn} ve Var", P_ft[tm & btts].sum())
            put("2_700", L, f"{tn} ve Yok", P_ft[tm & ~btts].sum())
    for rk, rv in (("1", i > j), ("0", i == j), ("2", i < j)):
        put("2_698", None, f"{rk} ve Var", P_ft[rv & btts].sum())
        put("2_698", None, f"{rk} ve Yok", P_ft[rv & ~btts].sum())
    # --- yarılar (yaklaşık)
    i1, j1 = np.indices(P1.shape)
    r1, r2 = _res3(P1), _res3(P2)
    for k, v in r1.items():
        put("2_88", None, k, v, HT)
    for k, v in r2.items():
        put("2_36", None, k, v, HT)
    put("2_77", None, "1 ve 0", r1["1"] + r1["0"], HT); put("2_77", None, "1 ve 2", r1["1"] + r1["2"], HT)
    put("2_77", None, "0 ve 2", r1["0"] + r1["2"], HT)
    b1 = (i1 >= 1) & (j1 >= 1)
    put("2_720", None, "Var", P1[b1].sum(), HT); put("2_720", None, "Yok", P1[~b1].sum(), HT)
    for rk, rv in (("1", i1 > j1), ("0", i1 == j1), ("2", i1 < j1)):
        put("2_699", None, f"{rk} ve Var", P1[rv & b1].sum(), HT)
        put("2_699", None, f"{rk} ve Yok", P1[rv & ~b1].sum(), HT)
    put("2_69", None, "Evet", r1["1"] * r2["1"], HT); put("2_69", None, "Hayır", 1 - r1["1"] * r2["1"], HT)
    put("2_72", None, "Evet", r1["2"] * r2["2"], HT); put("2_72", None, "Hayır", 1 - r1["2"] * r2["2"], HT)
    g1 = (i1 + j1)
    gg1 = np.arange(len(g1)) if False else None
    p_g1 = np.array([P1[(i1 + j1) == n].sum() for n in range(2 * MAXG + 1)])
    p_g2 = np.array([P2[(i1 + j1) == n].sum() for n in range(2 * MAXG + 1)])
    more2 = sum(p_g1[a] * p_g2[a + 1:].sum() for a in range(len(p_g1)))
    more1 = sum(p_g2[a] * p_g1[a + 1:].sum() for a in range(len(p_g2)))
    put("2_6", None, "1.", more1, HT); put("2_6", None, "2.", more2, HT)
    put("2_6", None, "Eşit", max(0.0, 1 - more1 - more2), HT)
    # 1. yarı / maç sonucu: iki yarının golleri bağımsız; FT = 1Y + 2Y (Poisson'lar bağımsız)
    n = 7
    a_, b_ = np.indices((n, n))
    p1 = P1[:n, :n]; p2 = P2[:n, :n]
    htfin = {}
    for ht_k, ht_m in (("1", a_ > b_), ("0", a_ == b_), ("2", a_ < b_)):
        for (x1, y1) in zip(*np.where(ht_m)):
            w1 = p1[x1, y1]
            for x2 in range(n):
                for y2 in range(n):
                    d = (x1 + x2) - (y1 + y2)
                    ft_k = "1" if d > 0 else ("0" if d == 0 else "2")
                    htfin[(ht_k, ft_k)] = htfin.get((ht_k, ft_k), 0.0) + w1 * p2[x2, y2]
    z = sum(htfin.values())
    for (hk, fk), v in htfin.items():
        put("2_90", None, f"{hk}/{fk}", v / z, HT)
    return out


def _fmt_sov(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return float(x)


def price_table(markets: pd.DataFrame, event_id, P_ft: np.ndarray, lam: float, mu: float) -> pd.DataFrame:
    """markets: iddaa uzun tablo (event_id, mkey, mname, sov, outcome, odd). Döner: model olasılığı + edge."""
    m = markets[markets["event_id"] == event_id]
    probs = price_event(P_ft, lam, mu)
    rows = []
    for r in m.itertuples():
        sov = _fmt_sov(r.sov)
        v = probs.get((r.mkey, sov, r.outcome))
        p, conf = (v if v else (np.nan, "model yok"))
        rows.append({"market": r.mname, "secim": r.outcome, "oran": r.odd, "model_p": p,
                     "edge": p * r.odd - 1 if v else np.nan, "guven": conf, "mkey": r.mkey, "sov": sov})
    return pd.DataFrame(rows)


def grid_from_probs(p_h: float, p_d: float, p_a: float, p_over25: float | None = None, n: int = 10):
    """Modelin 1X2 görüşü (+ varsa piyasanın Üst 2.5 olasılığı) ile uyumlu bir skor ızgarası.
    Skor modeli olmayan maçlar (UEFA) için: bağımsız Poisson λ, μ'yü bu olasılıklara oturtur."""
    from scipy.optimize import minimize
    g = np.arange(n + 1)
    i, j = np.indices((n + 1, n + 1))
    tgt = np.array([p_h, p_d, p_a] + ([p_over25] if p_over25 is not None else []), float)

    def grid(lam, mu):
        P = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        return P / P.sum()

    def loss(x):
        lam, mu = np.exp(x)
        P = grid(lam, mu)
        cur = [P[i > j].sum(), P[i == j].sum(), P[i < j].sum()] + ([P[(i + j) > 2.5].sum()] if p_over25 is not None else [])
        return float(np.sum((np.array(cur) - tgt) ** 2))

    r = minimize(loss, np.log([1.4, 1.1]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10})
    lam, mu = np.exp(r.x)
    return grid(lam, mu), float(lam), float(mu), float(r.fun)


BLEND_W = 0.5  # model ağırlığı; kalan piyasa
MAX_GAP = 0.05  # blend piyasanın marjsız olasılığından en fazla bu kadar ayrılabilir


def _add_sharp(t: pd.DataFrame, row: dict) -> None:
    """Pinnacle (yoksa ortalama) marjsız olasılığı: doğrudan fiyatlanan seçimlerde kendisi, diğerlerinde
    keskin 1X2 + 2.5 alt/üst'e oturtulan skor dağılımından türetilir."""
    from . import sharp
    t["sharp_p"], t["sharp_tip"], t["sharp_src"] = np.nan, None, None
    f = sharp.fair_from_row(row)
    if f is None:
        return
    P, lam, mu, err = grid_from_probs(f["h"], f["d"], f["a"], f["over25"])
    derived = price_event(P, lam, mu) if err <= 0.01 else {}
    for i, x in t.iterrows():
        sov = _fmt_sov(x["sov"])
        dp = sharp.direct_prob(f, x["mkey"], sov, x["secim"])
        if dp is not None:
            t.at[i, "sharp_p"], t.at[i, "sharp_tip"] = dp, "doğrudan"
        elif (x["mkey"], sov, x["secim"]) in derived:
            t.at[i, "sharp_p"], t.at[i, "sharp_tip"] = derived[(x["mkey"], sov, x["secim"])][0], "türetilmiş"
        else:
            continue
        t.at[i, "sharp_src"] = f["src"]


def scan(pred: pd.DataFrame, snap, models: dict, min_p: float = 0.0) -> pd.DataFrame:
    """İç lig modelinin kapsadığı ve iddaa ile eşleşen her maç için TÜM marketleri fiyatlar.
    pred: attach_iddaa çıktısı (iddaa_event_id dolu), models: {lig: DixonColes}."""
    if pred.empty or snap.markets.empty:
        return pd.DataFrame()
    parts = []
    # UEFA satırlarında iddaa_event_id yok: iddaa'daki adlarla olay tablosundan bul
    ev_idx = {}
    if "iddaa_home" in pred.columns and not snap.events.empty:
        ev_idx = {(e.home, e.away): int(e.event_id) for e in snap.events.itertuples()}
    for r in pred.itertuples():
        eid = getattr(r, "iddaa_event_id", float("nan"))
        if r.league == "UEFA":
            eid = ev_idx.get((getattr(r, "iddaa_home", None), getattr(r, "iddaa_away", None)), float("nan"))
        if pd.isna(eid):
            continue
        no_model = False
        if r.league == "UEFA":
            ou = snap.markets[(snap.markets["event_id"] == eid) & (snap.markets["mkey"] == "2_101")]
            ou = ou[ou["sov"].astype(float).round(2) == 2.5]
            p_over = None
            if len(ou) == 2 and set(ou["outcome"]) == {"Alt", "Üst"}:
                inv = 1 / ou.set_index("outcome")["odd"]
                p_over = float(inv["Üst"] / inv.sum())
            P, lam, mu, err = grid_from_probs(r.p_h, r.p_d, r.p_a, p_over)
            if err > 0.01:  # olasılıklara oturmadı (uç değerler): bu maçı atla
                continue
        else:
            m = models.get(r.league)
            no_model = m is None or r.home not in m._idx or r.away not in m._idx
            if no_model:  # model takımı tanımıyor: Pinnacle varsa yalnızca keskin fiyatla devam
                from . import sharp
                f = sharp.fair_from_row(r._asdict())
                if f is None:
                    continue
                P, lam, mu, err = grid_from_probs(f["h"], f["d"], f["a"], f["over25"])
                if err > 0.01:
                    continue
            else:
                P = m.score_matrix(r.home, r.away)
                lam, mu = m.rates(r.home, r.away)
        t = price_table(snap.markets, int(eid), P, lam, mu)
        if t.empty:
            continue
        if r.league != "UEFA" and no_model:
            t["model_p"], t["edge"] = np.nan, np.nan
        _add_sharp(t, r._asdict())
        t.insert(0, "mac", f"{r.home} - {r.away}")
        t.insert(1, "tarih", r.date)
        t.insert(2, "league", r.league)
        t.insert(3, "kickoff", getattr(r, "iddaa_start_utc", pd.NaT))
        t["home"], t["away"] = r.home, r.away
        parts.append(t)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    # piyasanın marjdan arındırılmış olasılığı (grup = maç x market x çizgi); çifte şans grupları 2'ye toplanır
    inv = 1.0 / df["oran"]
    tgt = np.where(df["mkey"].isin(["2_92", "2_77"]), 2.0, 1.0)
    gkey = [df["mac"], df["mkey"], df["sov"].astype(object).where(df["sov"].notna(), "-")]  # None da bir grup olsun
    df["fair_p"] = (inv / inv.groupby(gkey).transform("sum")) * tgt
    # modeli piyasaya %50 çek (Stack mantığı): yan marketlerde ham model test edilmedi
    raw = BLEND_W * df["model_p"] + (1 - BLEND_W) * df["fair_p"]
    capped = np.clip(raw, df["fair_p"] - MAX_GAP, df["fair_p"] + MAX_GAP)  # piyasadan en fazla 5 puan sapma
    df["blend_p"] = np.where(df["model_p"].notna(), capped, np.nan)
    df["blend_edge"] = df["blend_p"] * df["oran"] - 1
    return df[df["model_p"].fillna(0) >= min_p]
