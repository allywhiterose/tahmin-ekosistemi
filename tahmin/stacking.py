"""Piyasa-çıpalı düzeltme modeli.

Çoklu logit: z_k = log(p_piyasa_k) + X @ B[:, k] + b_k  ->  softmax.

Başlangıç noktası piyasa olasılığıdır. Özellikler (form, dinlenme, Dixon-Coles'un piyasadan
ayrıştığı yer) yalnızca KÜÇÜK bir düzeltme öğrenir; güçlü L2 (ridge) B'yi sıfıra çeker, yani
veri bir şey kanıtlamıyorsa model piyasayla aynı sonucu verir. "Her şeyi ezberleme" riskine karşı
asıl koruma budur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import market
from .features import FEATURES, KEYS

RES_IDX = {"H": 0, "D": 1, "A": 2}
ODDS_COLS = ["odds_h", "odds_d", "odds_a"]
DC_COLS = ["p_h", "p_d", "p_a"]
STACK_COLS = ["s_h", "s_d", "s_a"]


class MarketStacker:
    def __init__(self, ridge: float = 100.0, bias_ridge: float = 1.0):
        self.ridge = ridge
        self.bias_ridge = bias_ridge
        self.B = None
        self.b = None

    # -------------------------------------------------------------- tasarım
    @staticmethod
    def _base(df: pd.DataFrame) -> np.ndarray:
        return np.log(market.devig(df[ODDS_COLS].to_numpy(dtype=float), "power"))

    def _raw_X(self, df: pd.DataFrame):
        base = self._base(df)
        dc = np.log(np.clip(df[DC_COLS].to_numpy(dtype=float), 1e-6, 1.0))
        X = np.column_stack([df[FEATURES].to_numpy(dtype=float), dc - base])
        return X, base

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return np.clip(np.nan_to_num((X - self.mu) / self.sd, nan=0.0), -5.0, 5.0)

    # ----------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame) -> "MarketStacker":
        X, base = self._raw_X(df)
        y = df["res"].map(RES_IDX).to_numpy()
        self.mu = np.nan_to_num(np.nanmean(X, axis=0))
        self.sd = np.nan_to_num(np.nanstd(X, axis=0)) + 1e-6
        Xs = self._scale(X)
        n, k = Xs.shape
        Y = np.eye(3)[y]

        def f(p):
            B = p[:k * 3].reshape(k, 3)
            b = p[k * 3:]
            z = base + Xs @ B + b
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            P = e / e.sum(axis=1, keepdims=True)
            nll = (-np.log(P[np.arange(n), y] + 1e-12).sum()
                   + self.ridge * (B ** 2).sum() + self.bias_ridge * (b ** 2).sum())
            G = P - Y
            grad = np.concatenate([(Xs.T @ G + 2 * self.ridge * B).ravel(),
                                   G.sum(axis=0) + 2 * self.bias_ridge * b])
            return nll, grad

        res = minimize(f, np.zeros(k * 3 + 3), jac=True, method="L-BFGS-B")
        self.B = res.x[:k * 3].reshape(k, 3)
        self.b = res.x[k * 3:]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X, base = self._raw_X(df)
        z = base + self._scale(X) @ self.B + self.b
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def add_stack(bt: pd.DataFrame, feats: pd.DataFrame, refit_days: int = 14,
              min_train: int = 600, ridge: float = 100.0) -> pd.DataFrame:
    """Walk-forward: her blokta sadece o tarihten ÖNCEKİ maçlarla (tüm ligler birlikte) eğit,
    bloğun test maçlarını tahmin et. bt: DC tahminleri + 'is_test' kolonu."""
    d = bt.merge(feats, on=KEYS, how="left").sort_values("date").reset_index(drop=True)
    for c in STACK_COLS:
        d[c] = np.nan
    has = d[ODDS_COLS + DC_COLS].notna().all(axis=1) & d["res"].notna()
    test = d["is_test"] & has
    if not test.any():
        return d
    bs = d.loc[test, "date"].min().normalize()
    end = d["date"].max()
    while bs <= end:
        be = bs + pd.Timedelta(days=refit_days)
        blk = test & (d["date"] >= bs) & (d["date"] < be)
        if blk.any():
            train = d[has & (d["date"] < bs)]
            if len(train) >= min_train:
                st = MarketStacker(ridge).fit(train)
                d.loc[blk, STACK_COLS] = st.predict(d[blk])
        bs = be
    return d


def fit_from_backtest(bt: pd.DataFrame, ridge: float = 100.0, min_train: int = 600):
    """Kayıtlı backtest tablosundan (DC tahmini + özellikler + sonuç) bir stacker eğitir."""
    need = ODDS_COLS + DC_COLS + ["res"] + FEATURES
    if bt.empty or any(c not in bt.columns for c in need):
        return None
    d = bt.dropna(subset=ODDS_COLS + DC_COLS + ["res"])
    if len(d) < min_train:
        return None
    return MarketStacker(ridge).fit(d)
