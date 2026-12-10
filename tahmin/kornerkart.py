"""Korner ve kart analizi: veri kapsamı, takım etkisi var mı (geriye dönük test), iddaa marketleri.

Kaynak: football-data.co.uk maç istatistikleri (HC/AC korner, HY/AY sarı, HR/AR kırmızı, HF/AF faul).
Model: takım bazlı, zaman ağırlıklı oranlar (ev sahibi kazandığı/yediği korner, deplasman için aynısı),
lig ortalamasına doğru büzülmüş. Dağılım: negatif binom (korner/kart sayısı Poisson'dan daha dağınıktır).

Test: aylık ileri yürüyüş (her ay, yalnızca o aydan önceki maçlarla kurulur, o ay tahmin edilir).
Karşılaştırma: aynı dağılımla ama sadece lig ortalamasını kullanan "takımsız" model. Takım modeli bunu
anlamlı biçimde geçmiyorsa korner/kart kuponu kurmanın dayanağı yoktur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

HALF_LIFE = 180.0   # gün
PRIOR = 6.0         # büzülme: takımın kendi verisi kaç maç ağırlığına ulaşınca lig ortalamasından ayrılır
TARGETS = {
    "korner": (("h_corn", "a_corn"), [8.5, 9.5, 10.5, 11.5]),
    "kart": (("h_card", "a_card"), [3.5, 4.5, 5.5]),
}


def add_cards(m: pd.DataFrame) -> pd.DataFrame:
    """Kart sayısı = sarı + kırmızı (iddaa 'toplam kart' çoğu zaman böyle sayar; puan sistemi değil)."""
    m = m.copy()
    for s in ("h", "a"):
        y, r = f"{s}_yel", f"{s}_red"
        if y in m.columns:
            m[f"{s}_card"] = m[y] + m[r].fillna(0) if r in m.columns else m[y]
        else:
            m[f"{s}_card"] = np.nan
    return m


def coverage(m: pd.DataFrame) -> pd.DataFrame:
    m = add_cards(m)
    rows = []
    for lg, g in m.groupby("league"):
        c = g.dropna(subset=["h_corn", "a_corn"])
        k = g.dropna(subset=["h_card", "a_card"])
        tc, tk = c["h_corn"] + c["a_corn"], k["h_card"] + k["a_card"]
        rows.append({"lig": lg, "mac": len(g), "korner_veri": len(c), "kart_veri": len(k),
                     "korner_ort": tc.mean(), "korner_var/ort": tc.var() / tc.mean() if len(c) else np.nan,
                     "ev_korner": c["h_corn"].mean(), "dep_korner": c["a_corn"].mean(),
                     "kart_ort": tk.mean(), "kart_var/ort": tk.var() / tk.mean() if len(k) else np.nan})
    return pd.DataFrame(rows)


def team_rates(train: pd.DataFrame, hc: str, ac: str, asof: pd.Timestamp) -> dict:
    """Zaman ağırlıklı, büzülmüş takım oranları. Döner: lig ortalamaları + takım çarpanları."""
    t = train.dropna(subset=[hc, ac])
    w = 0.5 ** ((asof - t["date"]).dt.days / HALF_LIFE)
    LH, LA = np.average(t[hc], weights=w), np.average(t[ac], weights=w)

    def wmean(team_col, val, base):
        df = pd.DataFrame({"team": t[team_col], "v": t[val], "w": w})
        g = df.assign(vw=df["v"] * df["w"]).groupby("team")[["vw", "w"]].sum()
        return ((g["vw"] + PRIOR * base) / (g["w"] + PRIOR) / base).to_dict()
    return {"LH": LH, "LA": LA,
            "hf": wmean("home", hc, LH), "ha": wmean("home", ac, LA),   # evde kazandığı / yediği
            "af": wmean("away", ac, LA), "aa": wmean("away", hc, LH)}   # deplasmanda kazandığı / yediği


def predict_means(R: dict, home: str, away: str) -> tuple[float, float]:
    mh = R["LH"] * R["hf"].get(home, 1.0) * R["aa"].get(away, 1.0)
    ma = R["LA"] * R["af"].get(away, 1.0) * R["ha"].get(home, 1.0)
    return mh, ma


def nb_over(mu: np.ndarray, phi: float, line: float) -> np.ndarray:
    """P(toplam > line), toplam ~ NegBin(ort=mu, varyans=phi*mu). phi<=1 ise Poisson."""
    k = np.floor(line)
    if phi <= 1.0001:
        return stats.poisson.sf(k, mu)
    p = 1.0 / phi
    n = mu * p / (1 - p)
    return stats.nbinom.sf(k, n, p)


def walk_forward(m: pd.DataFrame, target: str, months: int = 12) -> pd.DataFrame:
    """Her lig için son `months` ay, aylık ileri yürüyüş. Döner: maç başına tahmin ve gerçek."""
    (hc, ac), _ = TARGETS[target]
    m = add_cards(m).dropna(subset=[hc, ac]).sort_values("date")
    out = []
    for lg, g in m.groupby("league"):
        if len(g) < 300:
            continue
        end = g["date"].max()
        for i in range(months, 0, -1):
            a = (end - pd.DateOffset(months=i)).normalize()
            b = a + pd.DateOffset(months=1)
            train, test = g[g["date"] < a], g[(g["date"] >= a) & (g["date"] < b)]
            if len(train) < 200 or test.empty:
                continue
            R = team_rates(train, hc, ac, a)
            tt = train[hc] + train[ac]
            phi = max(tt.tail(1500).var() / tt.tail(1500).mean(), 1.0)  # dağınıklık (lig, son ~4 sezon)
            for r in test.itertuples():
                mh, ma = predict_means(R, r.home, r.away)
                out.append({"league": lg, "date": r.date, "home": r.home, "away": r.away,
                            "mu": mh + ma, "mu_base": R["LH"] + R["LA"], "phi": phi,
                            "y": getattr(r, hc) + getattr(r, ac)})
    return pd.DataFrame(out)


def evaluate(wf: pd.DataFrame, target: str) -> pd.DataFrame:
    """Lig başına: MAE, korelasyon ve her çizgi için Brier (takım modeli vs lig ortalaması)."""
    _, lines = TARGETS[target]
    rows = []
    for lg, g in list(wf.groupby("league")) + [("TÜMÜ", wf)]:
        if g.empty:
            continue
        r = {"lig": lg, "n": len(g), "mae_model": (g["mu"] - g["y"]).abs().mean(),
             "mae_ort": (g["mu_base"] - g["y"]).abs().mean(),
             "korelasyon": np.corrcoef(g["mu"], g["y"])[0, 1] if g["mu"].std() > 0 else np.nan}
        gains = []
        for L in lines:
            pm = np.concatenate([nb_over(x["mu"].to_numpy(), x["phi"].iloc[0], L) for _, x in g.groupby("league")])
            pb = np.concatenate([nb_over(x["mu_base"].to_numpy(), x["phi"].iloc[0], L) for _, x in g.groupby("league")])
            yy = np.concatenate([(x["y"] > L).astype(float).to_numpy() for _, x in g.groupby("league")])
            bm, bb = np.mean((pm - yy) ** 2), np.mean((pb - yy) ** 2)
            r[f"brier_{L}"] = bm
            r[f"kazanc_{L}"] = (bb - bm) / bb * 100  # % iyileşme (pozitif = takım modeli iyi)
            gains.append(r[f"kazanc_{L}"])
        r["ort_kazanc_%"] = float(np.mean(gains))
        rows.append(r)
    return pd.DataFrame(rows)


def iddaa_markets(snap) -> pd.DataFrame:
    """iddaa'daki korner/kart marketleri: market adı, kodu, çizgi, seçenekler, ortalama marj, maç sayısı."""
    mk = snap.markets
    if mk is None or mk.empty:
        return pd.DataFrame()
    sel = mk[mk["mname"].str.contains("orner|Kart|kart", regex=True, na=False)]
    if sel.empty:
        return pd.DataFrame()
    g = sel.groupby(["mkey", "mname"])
    return g.agg(mac=("event_id", "nunique"), cizgiler=("sov", lambda s: sorted({x for x in s if pd.notna(x)})[:8]),
                 secenekler=("outcome", lambda s: sorted(set(s))[:6]), ort_marj=("margin", "mean")).reset_index()


def run(matches: pd.DataFrame, snap=None, log=print) -> dict:
    cov = coverage(matches)
    log("=== VERİ KAPSAMI (football-data) ===")
    for r in cov.to_dict("records"):
        log(f"{r['lig']}: {r['mac']} maç | korner verisi {r['korner_veri']}, ort {r['korner_ort']:.2f} "
            f"(ev {r['ev_korner']:.2f} / dep {r['dep_korner']:.2f}), varyans/ort {r['korner_var/ort']:.2f} | "
            f"kart verisi {r['kart_veri']}, ort {r['kart_ort']:.2f}, varyans/ort {r['kart_var/ort']:.2f}")
    res = {"coverage": cov}
    for tgt in TARGETS:
        wf = walk_forward(matches, tgt)
        if wf.empty:
            log(f"=== {tgt.upper()}: test için yeterli veri yok ===")
            continue
        ev = evaluate(wf, tgt)
        res[tgt] = ev
        log(f"=== {tgt.upper()}: takım modeli vs lig ortalaması (son 12 ay, aylık ileri yürüyüş) ===")
        for d in ev.to_dict("records"):
            br = " ".join(f"{k.split('_')[1]}:{v:+.1f}%" for k, v in d.items() if k.startswith("kazanc_"))
            log(f"{d['lig']}: n={d['n']} | MAE model {d['mae_model']:.2f} / ort {d['mae_ort']:.2f} | "
                f"korelasyon {d['korelasyon']:.3f} | Brier iyileşmesi {br} | ortalama {d['ort_kazanc_%']:+.1f}%")
    if snap is not None:
        im = iddaa_markets(snap)
        res["iddaa"] = im
        log("=== İDDAA KORNER/KART MARKETLERİ ===")
        if im.empty:
            log("iddaa bülteninde (liste uç noktası) korner/kart marketi bulunamadı")
        for r in im.itertuples():
            log(f"{r.mkey} | {r.mname} | {r.mac} maç | çizgiler {r.cizgiler} | seçenekler {r.secenekler} | "
                f"ort. marj %{(r.ort_marj - 1) * 100:.1f}")
    return res
