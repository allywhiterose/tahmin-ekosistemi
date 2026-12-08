"""Piyasa oranlarından olasılık çıkarma (devig), değer ve Kelly hesapları."""
from __future__ import annotations

import numpy as np


def implied(odds: np.ndarray) -> np.ndarray:
    return 1.0 / np.asarray(odds, dtype=float)


def overround(odds: np.ndarray) -> np.ndarray:
    """Satır başına toplam marj (1.05 = %5)."""
    return implied(odds).sum(axis=-1)


def devig_proportional(odds: np.ndarray) -> np.ndarray:
    q = implied(odds)
    return q / q.sum(axis=-1, keepdims=True)


def devig_power(odds: np.ndarray, iters: int = 60) -> np.ndarray:
    """Power yöntemi: sum(q**k) = 1 olacak k bulunur.
    Favori-uzun şans yanlılığını orantısal yönteme göre daha iyi düzeltir."""
    q = implied(odds)
    q = np.atleast_2d(q)
    lo = np.ones(len(q))
    hi = np.full(len(q), 8.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        s = (q ** mid[:, None]).sum(axis=1)
        too_big = s > 1
        lo = np.where(too_big, mid, lo)
        hi = np.where(too_big, hi, mid)
    k = (lo + hi) / 2
    out = q ** k[:, None]
    return out / out.sum(axis=1, keepdims=True)


def devig(odds: np.ndarray, method: str = "power") -> np.ndarray:
    odds = np.asarray(odds, dtype=float)
    fn = devig_power if method == "power" else devig_proportional
    out = fn(odds)
    return out[0] if odds.ndim == 1 else out


def edge(prob: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Beklenen getiri: p * oran - 1."""
    return np.asarray(prob) * np.asarray(odds) - 1.0


def kelly_fraction(prob, odds, fraction: float = 0.25, cap: float = 0.05):
    """Kesirli Kelly. Negatif edge -> 0. Bankroll'un en fazla `cap` oranı."""
    prob = np.asarray(prob, dtype=float)
    odds = np.asarray(odds, dtype=float)
    b = odds - 1.0
    f = np.where(b > 0, (prob * odds - 1.0) / b, 0.0)
    return np.clip(f * fraction, 0.0, cap)


def blend(p_model: np.ndarray, p_market: np.ndarray, w_market: float) -> np.ndarray:
    """Model ile piyasa olasılıklarını harmanlar (w_market=0 -> sadece model)."""
    p = (1 - w_market) * np.asarray(p_model) + w_market * np.asarray(p_market)
    return p / p.sum(axis=-1, keepdims=True)


MAX_GAP = 0.05  # model olasılığı çapadan (marjsız piyasadan) en fazla 5 puan sapabilir


def clamp_to_anchor(p, anchor, gap: float = MAX_GAP):
    """Olasılık vektörünü çapa +/- gap aralığına kıs, sonra toplamı 1 yap.
    Çapasız (piyasa dışı) modellerde sahte büyük edge'leri (mlb-sharp: çapasız model 30%+ uydurur) engeller."""
    import numpy as np
    p = np.asarray(p, float)
    a = np.asarray(anchor, float)
    q = np.clip(p, a - gap, a + gap)
    return q / q.sum()
