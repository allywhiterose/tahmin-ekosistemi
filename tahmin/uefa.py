"""UEFA Şampiyonlar Ligi verisi (lig kodu "CL").

Geçmiş sezonlar : openfootball/champions-league (CC0, football.txt biçimi) - sonuçlar, oran yok.
Güncel sezon    : football-data.org v4 API (FOOTBALL_DATA_ORG_TOKEN gerekir) - sonuç + fikstür.

Takım adları iki kaynakta da UEFA yazımıdır ("Arsenal FC"); openfootball'daki "(ENG)" ülke eki atılır.
CL maçlarında piyasa oranı yoktur; oranı iddaa'dan gelir (cli.cmd_gunluk -> attach_iddaa).
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

from .config import current_season_start, season_code
from .data import MATCH_COLS, load_matches, save_matches

LEAGUE = "CL"
OPENFOOTBALL_URL = "https://raw.githubusercontent.com/openfootball/champions-league/master/{y}-{yy}/cl.txt"
API_URL = "https://api.football-data.org/v4/competitions/CL/matches"

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
_DATE_RE = re.compile(r"^\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$")
_MATCH_RE = re.compile(r"^\s+(?:\d{1,2}:\d{2}\s+)?(?P<h>.+?)\s+v\s+(?P<a>.+?)\s+(?P<hg>\d+)-(?P<ag>\d+)(?P<rest>.*)$")
_AET_RE = re.compile(r"\((\d+)-(\d+),")


def _team(name: str) -> str:
    return re.sub(r"\s*\([A-Z]{3}\)\s*$", "", name).strip()


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=MATCH_COLS)


def _frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return _empty()
    df = pd.DataFrame(rows)
    df["res"] = np.where(df["hg"].isna(), None,
                         np.where(df["hg"] > df["ag"], "H", np.where(df["hg"] < df["ag"], "A", "D")))
    for c in MATCH_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["book_open"] = ""
    df["book_close"] = ""
    return df[MATCH_COLS]


def parse_openfootball(text: str, start_year: int) -> pd.DataFrame:
    """football.txt -> maç tablosu. Uzatmalı maçlarda 90 dakikalık skor alınır."""
    rows, cur_date = [], None
    season = season_code(start_year)
    for line in text.splitlines():
        d = _DATE_RE.match(line)
        if d:
            mon, day, yr = _MONTHS.get(d.group(1)), int(d.group(2)), d.group(3)
            if mon is None:
                cur_date = None
                continue
            year = int(yr) if yr else (start_year if mon >= 7 else start_year + 1)
            try:
                cur_date = pd.Timestamp(year=year, month=mon, day=day)
            except ValueError:
                cur_date = None
            continue
        m = _MATCH_RE.match(line)
        if not m or cur_date is None:
            continue
        hg, ag, rest = int(m["hg"]), int(m["ag"]), m["rest"]
        if "a.e.t." in rest or "pen." in rest:
            ft = _AET_RE.search(rest)
            if not ft:
                continue  # 90 dk skoru yoksa güvenme
            hg, ag = int(ft.group(1)), int(ft.group(2))
        rows.append({"league": LEAGUE, "season": season, "date": cur_date,
                     "home": _team(m["h"]), "away": _team(m["a"]), "hg": float(hg), "ag": float(ag)})
    return _frame(rows)


def _get(url: str, headers: dict | None = None, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tahmin-ekosistemi", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_history(n_seasons: int = 6, log=print, today=None) -> pd.DataFrame:
    """Güncel sezondan ÖNCEKİ n sezon (güncel sezon API'den gelir; çift kayıt olmasın)."""
    cur = current_season_start(today)
    parts = []
    for y in range(cur - n_seasons, cur):
        url = OPENFOOTBALL_URL.format(y=y, yy=f"{(y + 1) % 100:02d}")
        try:
            df = parse_openfootball(_get(url).decode("utf-8"), y)
        except Exception as exc:
            log(f"  ! CL {y}/{y + 1}: {type(exc).__name__}: {exc}")
            continue
        log(f"  CL {season_code(y)}: {len(df)} maç")
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else _empty()


def parse_api(payload: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """football-data.org v4 yanıtı -> (oynanmış, yaklaşan). 90 dakikalık skor: regularTime varsa o."""
    played, upcoming = [], []
    for m in payload.get("matches", []):
        try:
            when = pd.Timestamp(m["utcDate"]).tz_convert("UTC").tz_localize(None)
            home, away = m["homeTeam"]["name"], m["awayTeam"]["name"]
        except (KeyError, TypeError, ValueError):
            continue
        if not home or not away:  # kura çekilmemiş eleme turu
            continue
        row = {"league": LEAGUE, "season": season_code(current_season_start(when)),
               "date": when.normalize(), "home": home.strip(), "away": away.strip()}
        if m.get("status") == "FINISHED":
            sc = m.get("score") or {}
            ft = sc.get("regularTime") or sc.get("fullTime") or {}
            if ft.get("home") is None or ft.get("away") is None:
                continue
            played.append({**row, "hg": float(ft["home"]), "ag": float(ft["away"])})
        elif m.get("status") in ("SCHEDULED", "TIMED"):
            upcoming.append({**row, "hg": np.nan, "ag": np.nan})
    return _frame(played), _frame(upcoming).assign(season="fixture") if upcoming else _empty()


def fetch_api(token: str | None = None, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    token = token or os.environ.get("FOOTBALL_DATA_ORG_TOKEN")
    if not token:
        log("  ! CL: FOOTBALL_DATA_ORG_TOKEN yok; güncel sezon/fikstür atlandı")
        return _empty(), _empty()
    try:
        payload = json.loads(_get(API_URL, {"X-Auth-Token": token}).decode("utf-8"))
    except Exception as exc:
        log(f"  ! CL API: {type(exc).__name__}: {exc}")
        return _empty(), _empty()
    played, upcoming = parse_api(payload)
    log(f"  CL API: {len(played)} oynanmış, {len(upcoming)} yaklaşan maç "
        f"(sezon filtresi: {(payload.get('filters') or {}).get('season', 'varsayılan')})")
    return played, upcoming


def update_cl(db=None, n_seasons: int = 6, log=print) -> int:
    """CL geçmişini + güncel sezonu DB'ye ekler; fikstürleri mevcut fikstür tablosuna ekler.
    Hata hiçbir zaman çağıranı düşürmez (iç liglere dokunmaz)."""
    total = 0
    try:
        hist = fetch_history(n_seasons, log)
        played, upcoming = fetch_api(log=log)
        allm = pd.concat([x for x in (hist, played) if not x.empty], ignore_index=True) \
            if (not hist.empty or not played.empty) else _empty()
        if not allm.empty:
            save_matches(allm, db)
            total = len(allm)
        if not upcoming.empty:
            old = load_matches(db, "fixtures")
            keep = old[old["league"] != LEAGUE] if not old.empty else old
            save_matches(pd.concat([keep, upcoming], ignore_index=True), db, table="fixtures", replace=True)
    except Exception as exc:
        log(f"  ! CL güncelleme: {type(exc).__name__}: {exc}")
    return total
