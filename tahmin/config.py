"""Ortak ayarlar."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEFAULT_DB = Path(os.environ.get("TAHMIN_DB", DATA_DIR / "tahmin.db"))
DEMO_DB = DATA_DIR / "demo.db"

# football-data.co.uk lig kodları
LEAGUES = {
    "E0": "İngiltere Premier Lig",
    "E1": "İngiltere Championship",
    "SP1": "İspanya La Liga",
    "D1": "Almanya Bundesliga",
    "I1": "İtalya Serie A",
    "F1": "Fransa Ligue 1",
    "T1": "Türkiye Süper Lig",
    "N1": "Hollanda Eredivisie",
    "P1": "Portekiz Primeira Liga",
    "CL": "UEFA Şampiyonlar Ligi",
}
DEFAULT_LEAGUES = ["E0", "SP1", "D1", "I1", "F1", "T1"]

BASE_URL = "https://www.football-data.co.uk"
FIXTURES_URL = f"{BASE_URL}/fixtures.csv"


def season_code(start_year: int) -> str:
    """2024 -> '2425'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def last_seasons(n: int, today: date | None = None) -> list[str]:
    cur = current_season_start(today)
    return [season_code(cur - i) for i in range(n - 1, -1, -1)]
