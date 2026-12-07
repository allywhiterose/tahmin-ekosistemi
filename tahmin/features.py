"""Maç öncesi özellikler (sızıntısız): her özellik sadece O MAÇTAN ÖNCEKİ maçlardan hesaplanır.

Form penceresi son 5 maç (en az 3). Özellikler "ev sahibi − deplasman" farkıdır:
  f_sot         son 5 maçta isabetli şut farkı (atılan − yenen) farkı
  f_shot        son 5 maçta toplam şut farkı (atılan − yenen) farkı
  f_gd          son 5 maçta averaj farkı
  f_ppg         son 5 maçta maç başı puan farkı
  f_sot_venue   ev sahibinin SON EV maçları vs deplasman takımının SON DEPLASMAN maçları (isabetli şut)
  f_rest_diff   dinlenme günü farkı (2..14 gün aralığına kırpılır)
  f_rest_*_short  takım 3 gün veya daha az dinlendiyse 1
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["f_sot", "f_shot", "f_gd", "f_ppg", "f_sot_venue",
            "f_rest_diff", "f_rest_h_short", "f_rest_a_short"]
KEYS = ["league", "date", "home", "away"]
WINDOW, MIN_PERIODS = 5, 3


def _long(m: pd.DataFrame) -> pd.DataFrame:
    def side(is_home: bool) -> pd.DataFrame:
        a, b = ("h", "a") if is_home else ("a", "h")
        d = pd.DataFrame({
            "mid": m.index, "date": m["date"], "league": m["league"],
            "team": m["home"] if is_home else m["away"], "side": a,
            "sf": m[f"{a}_shots"], "sa": m[f"{b}_shots"],
            "tf": m[f"{a}_sot"], "ta": m[f"{b}_sot"],
            "gf": m["hg"] if is_home else m["ag"], "ga": m["ag"] if is_home else m["hg"],
        })
        return d

    L = pd.concat([side(True), side(False)], ignore_index=True)
    L["key"] = L["league"] + "|" + L["team"]
    L["vkey"] = L["key"] + "|" + L["side"]
    L["sot_net"] = L["tf"] - L["ta"]
    L["shot_net"] = L["sf"] - L["sa"]
    L["gd"] = L["gf"] - L["ga"]
    L["pts"] = np.where(L["gf"].isna(), np.nan,
                        np.where(L["gf"] > L["ga"], 3.0, np.where(L["gf"] == L["ga"], 1.0, 0.0)))
    return L.sort_values(["key", "date", "mid"]).reset_index(drop=True)


def _prior_mean(L: pd.DataFrame, col: str, group: str) -> pd.Series:
    """Her satır için, aynı gruptaki ÖNCEKİ 5 maçın ortalaması (kendisi hariç)."""
    return L.groupby(group, sort=False)[col].transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PERIODS).mean())


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """matches: sonuçlu + (isteğe bağlı) sonuçsuz yaklaşan maçlar. KEYS + FEATURES döner."""
    m = matches.reset_index(drop=True).copy()
    for c in ["h_shots", "a_shots", "h_sot", "a_sot"]:
        if c not in m.columns:
            m[c] = np.nan
    L = _long(m)
    for col, name in [("sot_net", "r_sot"), ("shot_net", "r_shot"), ("gd", "r_gd"), ("pts", "r_ppg")]:
        L[name] = _prior_mean(L, col, "key")
    L["v_sot"] = _prior_mean(L, "sot_net", "vkey")
    prev = L.groupby("key", sort=False)["date"].shift(1)
    L["rest"] = (L["date"] - prev).dt.days.clip(2, 14).fillna(7)

    H = L[L["side"] == "h"].set_index("mid")
    A = L[L["side"] == "a"].set_index("mid")
    F = pd.DataFrame(index=m.index)
    F["f_sot"] = H["r_sot"] - A["r_sot"]
    F["f_shot"] = H["r_shot"] - A["r_shot"]
    F["f_gd"] = H["r_gd"] - A["r_gd"]
    F["f_ppg"] = H["r_ppg"] - A["r_ppg"]
    F["f_sot_venue"] = H["v_sot"] - A["v_sot"]
    F["f_rest_diff"] = (H["rest"] - A["rest"]).clip(-7, 7)
    F["f_rest_h_short"] = (H["rest"] <= 3).astype(float)
    F["f_rest_a_short"] = (A["rest"] <= 3).astype(float)
    for k in KEYS:
        F[k] = m[k]
    return F[KEYS + FEATURES]
