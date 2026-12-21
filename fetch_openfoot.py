"""Récupère les résultats récents via OpenFoot API et les ajoute à data/recent_results.csv.
La clé est lue dans la variable d'environnement OF_KEY ou dans le fichier .env (jamais écrite dans le code).
Usage : python3 fetch_openfoot.py            (liste les compétitions)
        python3 fetch_openfoot.py comp_bundesliga_de deutschland
"""
import json, os, sys, urllib.request
from pathlib import Path

BASE = "https://openfootapi.com"

def key():
    k = os.environ.get("OF_KEY")
    if not k and Path(".env").exists():
        for l in Path(".env").read_text().splitlines():
            if l.startswith("OF_KEY="):
                k = l.split("=", 1)[1].strip()
    if not k:
        sys.exit("Clé absente : définis OF_KEY ou crée .env")
    return k

def get(path):
    r = urllib.request.Request(BASE + path, headers={"Authorization": "Bearer " + key()})
    with urllib.request.urlopen(r, timeout=30) as f:
        return json.load(f)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(json.dumps(get("/v1/competitions"), indent=1)[:4000]); sys.exit()
    comp, league = sys.argv[1:3]
    d = get(f"/v1/matches?competition={comp}&status=finished&limit=500")
    Path(f"data/openfoot_{league}.json").write_text(json.dumps(d))
    print("matchs reçus :", len(d.get("data", d)) if isinstance(d, dict) else len(d))
