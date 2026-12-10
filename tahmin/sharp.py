"""Keskin piyasa çapası: Pinnacle'ın marjsız oranı = maçın en iyi bilinen olasılığı.

Neden? Pinnacle düşük marjla ve profesyonel bahisçilere limit koymadan çalışır; kapanış oranı, bilinen
en isabetli olasılık tahminidir (akademik literatür: Kaunitz vd. 2017 "Beating the bookies with their own
numbers"). iddaa gibi yumuşak bir bahisçinin oranı Pinnacle'ın ADİL oranından yüksekse, o bahis bizim
modelimizden bağımsız olarak pozitif beklenen değerlidir. Kendi modelimiz piyasayı yendiğini henüz
kanıtlamadığı için, Pinnacle oranı olan maçlarda olasılığın birincil kaynağı budur.

Kapsam: football-data fixtures.csv (iç ligler + ek ligler). UEFA maçlarında Pinnacle oranı bu kaynakta yok.
  doğrudan  : 1X2, çifte şans (1X2'den toplanır), 2.5 alt/üst  -> Pinnacle'ın kendi fiyatı
  türetilmiş: diğer tüm tam maç / yarı marketleri -> Pinnacle 1X2 + 2.5 alt/üst'e oturtulmuş Poisson skor
              dağılımından (yaklaşık; bu yüzden iddaa'nın marjsız fiyatıyla karıştırılır)
Kaynak sırası: Pinnacle (PS) -> Betfair borsası (BFE; 2025'ten beri football-data'nın fikstür dosyasında
Pinnacle yok, borsa var) -> piyasa ortalaması (Avg, daha az keskin). Borsa fiyatının toplam marjı %6'yı
aşıyorsa (likidite zayıf) o kaynak atlanır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import market

DIRECT = {"1_1", "2_92"}          # 2_101 yalnızca sov=2.5 için doğrudan
SHARP_SOURCES = ("Pinnacle", "Betfair borsası")   # keskin sayılan kaynaklar
MAX_EXCHANGE_OVERROUND = 1.06


def fair_from_row(r) -> dict | None:
    """pred satırından marjsız keskin olasılıklar. Döner: {src, h, d, a, over25|None} veya None."""
    for src, pre in (("Pinnacle", "ps"), ("Betfair borsası", "bfe"), ("Ortalama", "avg")):
        o = np.array([r.get(f"{pre}_h"), r.get(f"{pre}_d"), r.get(f"{pre}_a")], dtype=float)
        if np.isnan(o).any() or (o <= 1.0).any():
            continue
        if pre == "bfe" and (1 / o).sum() > MAX_EXCHANGE_OVERROUND:
            continue
        h, d, a = market.devig(o, "power")
        ou = np.array([r.get(f"{pre}_over"), r.get(f"{pre}_under")], dtype=float)
        over = None
        if not np.isnan(ou).any() and (ou > 1.0).all() and not (pre == "bfe" and (1 / ou).sum() > MAX_EXCHANGE_OVERROUND):
            over = float(market.devig(ou, "power")[0])
        return {"src": src, "h": float(h), "d": float(d), "a": float(a), "over25": over}
    return None


def direct_prob(f: dict, mkey: str, sov, outcome: str):
    """Pinnacle'ın doğrudan fiyatladığı seçimler; yoksa None."""
    if mkey == "1_1":
        return {"1": f["h"], "0": f["d"], "2": f["a"]}.get(outcome)
    if mkey == "2_92":
        return {"1 ve 0": f["h"] + f["d"], "1 ve 2": f["h"] + f["a"], "0 ve 2": f["d"] + f["a"]}.get(outcome)
    if mkey == "2_101" and sov is not None and pd.notna(sov) and abs(float(sov) - 2.5) < 1e-6 and f["over25"] is not None:
        return {"Üst": f["over25"], "Alt": 1 - f["over25"]}.get(outcome)
    return None
