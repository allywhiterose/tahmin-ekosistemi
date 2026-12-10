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

# ek maç istatistikleri (football-data kolonları)
STAT_MAP = {"h_shots": "HS", "a_shots": "AS", "h_sot": "HST", "a_sot": "AST",
            "h_corn": "HC", "a_corn": "AC", "h_foul": "HF", "a_foul": "AF",
            "h_yel": "HY", "a_yel": "AY", "h_red": "HR", "a_red": "AR"}

# keskin piyasa (Pinnacle, Betfair borsası) ve piyasa ortalaması: 1X2 ve 2.5 alt/üst — iddaa'yı kıyaslamak için çapa
SHARP_MAP = {"ps_h": "PSH", "ps_d": "PSD", "ps_a": "PSA", "ps_over": "P>2.5", "ps_under": "P<2.5",
             "bfe_h": "BFEH", "bfe_d": "BFED", "bfe_a": "BFEA", "bfe_over": "BFE>2.5", "bfe_under": "BFE<2.5",
             "avg_h": "AvgH", "avg_d": "AvgD", "avg_a": "AvgA", "avg_over": "Avg>2.5", "avg_under": "Avg<2.5"}

MATCH_COLS = (
    ["league", "season", "date", "home", "away", "hg", "ag", "res"]
    + [f"{p}_{o}" for p in _ODDS_MAP for o in "hda"]
    + list(STAT_MAP)
    + list(SHARP_MAP)
    + ["book_open", "book_close"]
)


def _pick_odds_row(raw: pd.DataFrame, prefixes: list[str]):
    """Her satır için H/D/A'nın ÜÇÜ de dolu olan ilk bahisçiyi seçer (karışık kaynak olmasın).
    Döner: (n,3) oran dizisi, satır başına kaynak öneki."""
    n = len(raw)
    out = np.full((n, 3), np.nan)
    src = np.full(n, "", dtype=object)
    done = np.zeros(n, dtype=bool)
    for p in prefixes:
        cols = [f"{p}H", f"{p}D", f"{p}A"]
        if not all(c in raw.columns for c in cols):
            continue
        vals = raw[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        ok = (vals > 1.0).all(axis=1) & ~done
        out[ok] = vals[ok]
        src[ok] = p
        done |= ok
    return out, src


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
        vals, src = _pick_odds_row(raw, prefixes)
        for i, letter in enumerate("hda"):
            df[f"{target}_{letter}"] = vals[:, i]
        if target == "odds":
            df["book_open"] = src
        elif target == "close":
            df["book_close"] = src
    for tgt, col in {**STAT_MAP, **SHARP_MAP}.items():
        df[tgt] = pd.to_numeric(raw[col], errors="coerce") if col in raw.columns else np.nan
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
