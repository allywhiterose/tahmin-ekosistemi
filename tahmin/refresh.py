"""Tek komutla: veriyi indir + backtest'i yeniden çalıştırıp DB'ye kaydet."""
from __future__ import annotations

from . import backtest as bt_mod
from . import data, uefa
from .config import DEFAULT_DB, DEFAULT_LEAGUES, last_seasons


def refresh(db=None, leagues: list[str] | None = None, seasons: int = 6,
            test_seasons: int = 2, log=print) -> bool:
    db = db or DEFAULT_DB
    leagues = leagues or DEFAULT_LEAGUES
    data.update_all(leagues, last_seasons(seasons), db, log)
    uefa.update_cl(db, seasons, log)  # CL: backtest/stack dışı; yalnızca veri + Dixon-Coles
    matches = data.load_matches(db, leagues=leagues)  # backtest yalnızca iç ligler (CL'de oran yok)
    if matches.empty:
        log("Veri indirilemedi; backtest atlandı.")
        return False
    bt = bt_mod.run_backtest(matches, leagues, test_seasons, log=log)
    if bt.empty:
        log("Backtest sonucu boş.")
        return False
    out = bt.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    with data.connect(db) as con:
        out.to_sql("backtest", con, if_exists="replace", index=False)
    log(f"Backtest kaydedildi: {len(out)} maç.")
    return True
