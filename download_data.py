"""Télécharge les données de football (open data, GitHub) dans ./data
- Clubs : openfootball (Premier League, Bundesliga, Liga, Serie A, Ligue 1 si dispo)
- Sélections : martj42/international_results (1872 -> aujourd'hui)
Relancer ce script pour rafraîchir les données avant de ré-entraîner.
"""
import sys
import urllib.request
from pathlib import Path

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
DATA.mkdir(parents=True, exist_ok=True)

LEAGUES = {
    "england": ["1-premierleague"],
    "deutschland": ["1-bundesliga"],
    "espana": ["1-liga"],
    "italy": ["1-seriea"],
    "france": ["1-ligue1"],
}
SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2019, 2027)]


def get(url, dest):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            dest.write_bytes(r.read())
        return True
    except Exception:
        return False


ok = 0
for country, files in LEAGUES.items():
    for season in SEASONS:
        for f in files:
            url = f"https://raw.githubusercontent.com/openfootball/{country}/master/{season}/{f}.txt"
            if get(url, DATA / f"{country}_{season}.txt"):
                ok += 1
                print("OK ", country, season)
get("https://raw.githubusercontent.com/martj42/international_results/master/results.csv",
    DATA / "intl.csv")
# Premier League : xG, minutes, cartons, état des joueurs (Fantasy Premier League)
for season in ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]:
    for f in ["gws/merged_gw.csv", "players_raw.csv", "teams.csv"]:
        dest = DATA / "fpl" / season / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        get(f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/{f}", dest)
print(f"{ok} saisons de clubs + résultats internationaux téléchargés dans {DATA}")
