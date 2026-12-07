import io

import numpy as np
import pandas as pd

from tahmin import data

# football-data.co.uk formatında küçük bir örnek (gerçek şema; iki tarih biçimi karışık)
CSV = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,HC,AC,B365H,B365D,B365A,PSH,PSD,PSA,PSCH,PSCD,PSCA,MaxH,MaxD,MaxA,AvgH,AvgD,AvgA
T1,09/08/2024,17:00,Galatasaray,Hatayspor,3,1,H,15,6,7,2,8,3,1.30,5.50,9.00,1.33,5.60,9.50,1.31,5.80,10.0,1.36,5.9,10.5,1.31,5.5,9.2
T1,10/08/24,20:00,Fenerbahce ,Antalyaspor,1,1,D,10,9,4,3,5,4,1.45,4.60,6.50,,,,,,,1.5,4.8,7.0,1.44,4.5,6.4
T1,11/08/2024,20:00,Besiktas,Rizespor,,,,,,,,,,1.80,3.60,4.40,1.82,3.70,4.50,,,,1.9,3.8,4.6,1.8,3.6,4.3
,,,,,,,,,,,,,,,,,,,,,,,,,,,,
"""


def test_normalize_football_data_schema():
    raw = pd.read_csv(io.StringIO(CSV))
    df = data.normalize(raw, "T1", "2425")
    assert len(df) == 3  # boş satır atıldı
    assert list(df.columns) == data.MATCH_COLS
    assert df.loc[0, "date"] == pd.Timestamp("2024-08-09")
    assert df.loc[1, "date"] == pd.Timestamp("2024-08-10")  # iki haneli yıl
    assert df.loc[1, "home"] == "Fenerbahce"  # boşluk temizlendi
    assert df["res"].tolist()[:2] == ["H", "D"]
    # Pinnacle varsa Pinnacle, yoksa Bet365'e düşer
    assert df.loc[0, "odds_h"] == 1.33
    assert df.loc[1, "odds_h"] == 1.45
    # kapanış: PSC varsa o; yoksa NaN (AvgC/B365C kolonları dosyada yok)
    assert df.loc[0, "close_h"] == 1.31
    assert np.isnan(df.loc[1, "close_h"])
    assert df.loc[0, "best_h"] == 1.36
    # istatistikler ve bahisçi kaynağı
    assert df.loc[0, "h_shots"] == 15 and df.loc[0, "a_sot"] == 2 and df.loc[1, "h_corn"] == 5
    assert df.loc[0, "book_open"] == "PS" and df.loc[0, "book_close"] == "PSC"
    assert df.loc[1, "book_open"] == "B365" and df.loc[1, "book_close"] == ""
    # PS'nin H/D/A'sı eksik tamamlanmaz: satır ya tamamen PS ya tamamen başka bahisçi
    assert df.loc[2, "odds_h"] == 1.82


def test_save_and_load_dedup(tmp_path):
    raw = pd.read_csv(io.StringIO(CSV))
    df = data.normalize(raw, "T1", "2425").dropna(subset=["hg"])
    db = tmp_path / "t.db"
    data.save_matches(df, db)
    data.save_matches(df, db)  # ikinci kez yazınca çoğalmamalı
    out = data.load_matches(db)
    assert len(out) == 2
    assert out["date"].is_monotonic_increasing
