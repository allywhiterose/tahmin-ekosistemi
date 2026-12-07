"""Veri toplama hattı: football-data.co.uk CSV'leri -> temiz tablo -> SQLite.

Tablolar:
  matches   : oynanmış maçlar (sonuç + oranlar)
  fixtures  : yaklaşan maçlar (oranlarla)

Oran kolonları normalize edilir:
  odds_h/d/a  : maç öncesi oran (Pinnacle > Bet365 > ortalama)
  close_h/d/a : kapanış oranı (Pinnacle kapanış > ortalama kapanış > Bet365 kapanış)
  best_h/d/a  : piyasadaki en yüksek oran (varsa)
"""
from __future__ import annotations

import io
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BASE_URL, DEFAULT_DB, FIXTURES_URL

# (hedef kolon öneki, öncelik sırasına göre kaynak önekleri)
_ODDS_MAP = {
    "odds": ["PS", "B365", "Avg", "BW", "IW"],
    "close": ["PSC", "AvgC", "B365C"],
    "best": ["Max", "MaxC"],
}

MATCH_COLS = (
    ["league", "season", "date", "home", "away", "hg", "ag", "res"]
    + [f"{p}_{o}" for p in _ODDS_MAP for o in "hda"]
)


def _pick_odds(raw: pd.DataFrame, prefixes: list[str], outcome: str) -> pd.Series:
    """Öncelik sırasına göre ilk dolu oranı al (satır bazında)."""
    out = pd.Series(np.nan, index=raw.index, dtype=float)
    for p in prefixes:
        col = f"{p}{outcome}"
        if col in raw.columns:
            vals = pd.to_numeric(raw[col], errors="coerce")
            out = out.fillna(vals)
    out[out <= 1.0] = np.nan
    return out


def normalize(raw: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    """Ham football-data CSV'sini standart şemaya çevirir."""
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
    df = pd.DataFrame(index=raw.index)
    df["league"] = league
    df["season"] = season
    df["date"] = pd.to_datetime(raw["Date"], dayfirst=True, format="mixed", errors="coerce")
    df["home"] = raw["HomeTeam"].astype(str).str.strip()
    df["away"] = raw["AwayTeam"].astype(str).str.strip()
    if "FTHG" in raw.columns:
        df["hg"] = pd.to_numeric(raw["FTHG"], errors="coerce")
        df["ag"] = pd.to_numeric(raw["FTAG"], errors="coerce")
    else:  # fixtures
        df["hg"] = np.nan
        df["ag"] = np.nan
    df["res"] = np.where(
        df["hg"].isna(), None,
        np.where(df["hg"] > df["ag"], "H", np.where(df["hg"] < df["ag"], "A", "D")),
    )
    for target, prefixes in _ODDS_MAP.items():
        for outcome, letter in (("H", "h"), ("D", "d"), ("A", "a")):
            df[f"{target}_{letter}"] = _pick_odds(raw, prefixes, outcome)
    df = df.dropna(subset=["date"])
    return df[MATCH_COLS].reset_index(drop=True)


def _download(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 tahmin-ekosistemi"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _read_csv(content: bytes) -> pd.DataFrame:
    # football-data dosyaları bazen latin-1, bazen bozuk satırlı
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    return pd.read_csv(io.StringIO(text), on_bad_lines="skip")


def fetch_season(league: str, season: str) -> pd.DataFrame:
    url = f"{BASE_URL}/mmz4281/{season}/{league}.csv"
    raw = _read_csv(_download(url))
    df = normalize(raw, league, season)
    return df.dropna(subset=["hg", "ag"]).reset_index(drop=True)


def fetch_fixtures(leagues: list[str]) -> pd.DataFrame:
    raw = _read_csv(_download(FIXTURES_URL))
    raw = raw[raw["Div"].isin(leagues)]
    parts = []
    for league, grp in raw.groupby("Div"):
        parts.append(normalize(grp, league, "fixture"))
    if not parts:
        return pd.DataFrame(columns=MATCH_COLS)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- SQLite
def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path or DEFAULT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def save_matches(df: pd.DataFrame, db_path=None, table: str = "matches", replace: bool = False) -> None:
    """Maçları kaydeder. replace=False ise (league, season, date, home, away) tekilleştirir."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    with connect(db_path) as con:
        if replace:
            out.to_sql(table, con, if_exists="replace", index=False)
            return
        try:
            old = pd.read_sql(f"SELECT * FROM {table}", con)
            out = pd.concat([old, out], ignore_index=True)
        except Exception:
            pass
        out = out.drop_duplicates(subset=["league", "date", "home", "away"], keep="last")
        out.to_sql(table, con, if_exists="replace", index=False)


def load_matches(db_path=None, table: str = "matches", leagues: list[str] | None = None) -> pd.DataFrame:
    with connect(db_path) as con:
        try:
            df = pd.read_sql(f"SELECT * FROM {table}", con, parse_dates=["date"])
        except Exception:
            return pd.DataFrame(columns=MATCH_COLS)
    if leagues:
        df = df[df["league"].isin(leagues)]
    return df.sort_values("date").reset_index(drop=True)


def update_all(leagues: list[str], seasons: list[str], db_path=None, log=print) -> int:
    """Tüm lig/sezon CSV'lerini indirip DB'ye yazar. Hata veren dosyayı atlar."""
    total = 0
    for lg in leagues:
        for ss in seasons:
            try:
                df = fetch_season(lg, ss)
            except Exception as exc:  # ağ/format hatası tek dosyayı düşürmesin
                log(f"  ! {lg} {ss}: {exc}")
                continue
            save_matches(df, db_path)
            total += len(df)
            log(f"  {lg} {ss}: {len(df)} maç")
    try:
        fx = fetch_fixtures(leagues)
        save_matches(fx, db_path, table="fixtures", replace=True)
        log(f"  fixtures: {len(fx)} yaklaşan maç")
    except Exception as exc:
        log(f"  ! fixtures: {exc}")
    return total
