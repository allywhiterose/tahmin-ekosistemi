"""Zaman ağırlıklı Dixon-Coles modeli (analitik gradyanlı).

Her takım için hücum (att) ve savunma (dfn) gücü, ortak ev avantajı (ha) ve
düşük skorlar için bağımlılık parametresi (rho) tahmin edilir.

  lam (ev gol beklentisi)  = exp(c + ha + att[ev] - dfn[dep])
  mu  (dep gol beklentisi) = exp(c + att[dep] - dfn[ev])

dfn yüksek = savunma güçlü (az gol yer). Eski maçların ağırlığı
0.5 ** (gün / half_life_days) ile azalır.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    t[m00] = 1 - lam[m00] * mu[m00] * rho
    t[m01] = 1 + lam[m01] * rho
    t[m10] = 1 + mu[m10] * rho
    t[m11] = 1 - rho
    return t


@dataclass
class DixonColes:
    half_life_days: float = 365.0
    ridge: float = 0.05
    max_goals: int = 10
    # fit sonrası dolar
    teams: list[str] = field(default_factory=list)
    params: np.ndarray | None = None
    _idx: dict = field(default_factory=dict)

    # ------------------------------------------------------------ yardımcılar
    def _unpack(self, p, n):
        c, ha, rho = p[0], p[1], p[2]
        att = p[3:3 + n]
        dfn = p[3 + n:3 + 2 * n]
        return c, ha, rho, att - att.mean(), dfn - dfn.mean()

    def _objective(self, p, h, a, x, y, w, n):
        c, ha, rho, att, dfn = self._unpack(p, n)
        eh = c + ha + att[h] - dfn[a]
        ea = c + att[a] - dfn[h]
        lam, mu = np.exp(eh), np.exp(ea)
        tau = np.maximum(_tau(x, y, lam, mu, rho), 1e-10)
        ll = x * eh - lam + y * ea - mu + np.log(tau)
        nll = -(w * ll).sum() + self.ridge * ((att ** 2).sum() + (dfn ** 2).sum())

        # --- gradyan
        gh = x - lam
        ga = y - mu
        g_rho = np.zeros_like(lam)
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)
        gh = gh.astype(float)
        ga = ga.astype(float)
        d00 = -lam * mu * rho / tau
        gh[m00] += d00[m00]
        ga[m00] += d00[m00]
        g_rho[m00] = (-lam * mu / tau)[m00]
        gh[m01] += (lam * rho / tau)[m01]
        g_rho[m01] = (lam / tau)[m01]
        ga[m10] += (mu * rho / tau)[m10]
        g_rho[m10] = (mu / tau)[m10]
        g_rho[m11] = (-1.0 / tau)[m11]

        wh, wa = w * gh, w * ga
        g_att = np.bincount(h, wh, n) + np.bincount(a, wa, n)
        g_dfn = -(np.bincount(a, wh, n) + np.bincount(h, wa, n))
        grad = np.zeros_like(p)
        grad[0] = -(wh.sum() + wa.sum())
        grad[1] = -wh.sum()
        grad[2] = -(w * g_rho).sum()
        grad[3:3 + n] = -(g_att - g_att.mean()) + 2 * self.ridge * att
        grad[3 + n:] = -(g_dfn - g_dfn.mean()) + 2 * self.ridge * dfn
        return nll, grad

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, as_of=None, init: "DixonColes | None" = None) -> "DixonColes":
        """df: date, home, away, hg, ag kolonları. as_of sonrası maçlar kullanılmaz.
        init: önceki fit edilmiş model; parametreleri başlangıç noktası olarak (isimle eşleyerek)
        kullanılır, yakınsamayı birkaç kat hızlandırır (sonuç aynıdır)."""
        as_of = (
            pd.Timestamp(as_of) if as_of is not None
            else df["date"].max() + pd.Timedelta(days=1)
        )
        df = df[df["date"] < as_of]
        if len(df) < 30:
            raise ValueError("Modeli eğitmek için en az 30 maç gerekir.")
        self.teams = sorted(set(df["home"]) | set(df["away"]))
        self._idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = df["home"].map(self._idx).to_numpy()
        a = df["away"].map(self._idx).to_numpy()
        x = df["hg"].to_numpy(dtype=int)
        y = df["ag"].to_numpy(dtype=int)
        age = (as_of - df["date"]).dt.days.to_numpy(dtype=float)
        w = 0.5 ** (age / self.half_life_days)

        p0 = np.zeros(3 + 2 * n)
        p0[0] = np.log(max((x.mean() + y.mean()) / 2, 0.5))
        p0[1] = 0.25
        if init is not None and init.params is not None:
            n0 = len(init.teams)
            p0[:3] = init.params[:3]
            for t, i in self._idx.items():
                j = init._idx.get(t)
                if j is not None:
                    p0[3 + i] = init.params[3 + j]
                    p0[3 + n + i] = init.params[3 + n0 + j]
        bounds = [(None, None), (None, None), (-0.3, 0.3)] + [(None, None)] * (2 * n)
        res = minimize(
            self._objective, p0, args=(h, a, x, y, w, n),
            jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 500},
        )
        c, ha, rho, att, dfn = self._unpack(res.x, n)
        self.params = np.concatenate([[c, ha, rho], att, dfn])
        self.converged_ = bool(res.success)
        return self

    # --------------------------------------------------------------- tahmin
    @property
    def c(self): return self.params[0]
    @property
    def ha(self): return self.params[1]
    @property
    def rho(self): return self.params[2]

    def _att_def(self, team: str):
        n = len(self.teams)
        i = self._idx.get(team)
        if i is None:  # yeni/bilinmeyen takım -> lig ortalaması
            return 0.0, 0.0
        return self.params[3 + i], self.params[3 + n + i]

    def rates(self, home: str, away: str) -> tuple[float, float]:
        ah, dh = self._att_def(home)
        aa, da = self._att_def(away)
        lam = np.exp(self.c + self.ha + ah - da)
        mu = np.exp(self.c + aa - dh)
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        lam, mu = self.rates(home, away)
        g = np.arange(self.max_goals + 1)
        P = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        P[0, 0] *= 1 - lam * mu * self.rho
        P[0, 1] *= 1 + lam * self.rho
        P[1, 0] *= 1 + mu * self.rho
        P[1, 1] *= 1 - self.rho
        return P / P.sum()

    def predict(self, home: str, away: str) -> dict:
        P = self.score_matrix(home, away)
        i, j = np.indices(P.shape)
        lam, mu = self.rates(home, away)
        return {
            "p_h": float(P[i > j].sum()),
            "p_d": float(P[i == j].sum()),
            "p_a": float(P[i < j].sum()),
            "p_over25": float(P[(i + j) >= 3].sum()),
            "p_btts": float(P[1:, 1:].sum()),
            "xg_h": lam,
            "xg_a": mu,
        }

    def ratings(self) -> pd.DataFrame:
        n = len(self.teams)
        att = self.params[3:3 + n]
        dfn = self.params[3 + n:]
        out = pd.DataFrame({"takim": self.teams, "hucum": att, "savunma": dfn})
        out["genel"] = out["hucum"] + out["savunma"]
        return out.sort_values("genel", ascending=False).reset_index(drop=True)
