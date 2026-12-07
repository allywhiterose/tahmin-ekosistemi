"""Takım adı eşleştirme: iddaa (Türkçe/kısaltmalı) <-> football-data adları."""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_TR = str.maketrans({"ç": "c", "Ç": "c", "ğ": "g", "Ğ": "g", "ı": "i", "İ": "i", "ö": "o", "Ö": "o",
                     "ş": "s", "Ş": "s", "ü": "u", "Ü": "u", "â": "a", "î": "i", "û": "u"})
# eşleşmeye katkısı olmayan ekler
_STOP = {"fc", "cf", "sk", "spor", "as", "ac", "afc", "fk", "sc", "ssc", "ud", "rc", "rcd", "cd", "sv",
         "vfb", "vfl", "fsv", "us", "ss", "fsk", "kulubu", "futbol", "club"}

# normalize edilmiş ad -> kanonik ad (football-data yazımına yakın)
ALIASES = {
    "manchester united": "man united", "man utd": "man united",
    "manchester city": "man city", "tottenham hotspur": "tottenham", "spurs": "tottenham",
    "newcastle united": "newcastle", "newcastle utd": "newcastle", "wolverhampton": "wolves",
    "wolverhampton wanderers": "wolves", "nottingham forest": "nott m forest", "nottm forest": "nott m forest",
    "nott m forest": "nott m forest", "brighton hove albion": "brighton", "west ham united": "west ham",
    "leicester city": "leicester", "leeds united": "leeds", "crystal palace": "crystal palace",
    "borussia dortmund": "dortmund", "b dortmund": "dortmund", "bor dortmund": "dortmund",
    "borussia monchengladbach": "m gladbach", "b monchengladbach": "m gladbach", "gladbach": "m gladbach",
    "monchengladbach": "m gladbach", "bayer leverkusen": "leverkusen", "bayern munchen": "bayern munich",
    "bayern munih": "bayern munich", "bayern munich": "bayern munich", "eintracht frankfurt": "ein frankfurt",
    "e frankfurt": "ein frankfurt", "union berlin": "union berlin", "werder bremen": "werder bremen",
    "atletico madrid": "ath madrid", "atletico m": "ath madrid", "athletic bilbao": "ath bilbao",
    "athletic club": "ath bilbao", "real betis": "betis", "real sociedad": "sociedad", "celta vigo": "celta",
    "rayo vallecano": "vallecano", "espanyol": "espanol", "deportivo alaves": "alaves", "real oviedo": "oviedo",
    "paris saint germain": "paris sg", "psg": "paris sg", "paris st germain": "paris sg",
    "olympique marseille": "marseille", "olympique lyon": "lyon", "olympique lyonnais": "lyon",
    "saint etienne": "st etienne", "as monaco": "monaco", "stade rennais": "rennes",
    "internazionale": "inter", "inter milan": "inter", "ac milan": "milan", "hellas verona": "verona",
    "istanbul basaksehir": "buyuksehyr", "basaksehir": "buyuksehyr", "ibb": "buyuksehyr",
    "adana demirspor": "ad demirspor", "demirspor": "ad demirspor", "genclerbirligi": "genclerbirligi",
    "kasimpasa": "kasimpasa", "goztepe": "goztep", "eyupspor": "eyupspor", "gaziantep": "gaziantep",
    "gaziantep fk": "gaziantep", "caykur rizespor": "rizespor", "rizespor": "rizespor",
    "fatih karagumruk": "karagumruk", "konyaspor": "konyaspor", "alanyaspor": "alanyaspor",
}


def norm(name: str) -> str:
    s = name.translate(_TR).casefold()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    toks = [t for t in s.split() if t not in _STOP]
    return " ".join(toks)


def canon(name: str) -> str:
    n = norm(name)
    return ALIASES.get(n, n)


def name_score(a: str, b: str) -> float:
    """0..1 benzerlik. Kanonik ad aynıysa 1.0; biri diğerini içeriyorsa 0.92; ortak anlamlı sözcük 0.85."""
    ca, cb = canon(a), canon(b)
    if not ca or not cb:
        return 0.0
    if ca == cb:
        return 1.0
    ta, tb = set(ca.split()), set(cb.split())
    if len(ca) >= 4 and len(cb) >= 4 and (ca in cb or cb in ca):
        return 0.92
    if any(len(t) >= 5 for t in ta & tb):
        return 0.85
    return SequenceMatcher(None, ca, cb).ratio()
