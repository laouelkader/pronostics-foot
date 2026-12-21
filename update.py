"""Mise à jour complète : données -> recoupement -> réentraînement -> prédictions des matchs à venir.

Usage :  python update.py            (en ligne, clé OF_KEY requise pour OpenFoot)
         python update.py --offline  (sans appel API : réentraîne et prédit avec les données présentes)
La clé API se lit dans la variable d'environnement OF_KEY (secret GitHub) ou dans .env, jamais dans le code.
"""
import json, os, subprocess, sys, urllib.error, urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from foot_model import norm_team

BASE = "https://openfootapi.com/v1"
COMPS = {"england": "comp_premier_league_eng", "espana": "comp_laliga_es", "italy": "comp_serie_a_it",
         "deutschland": "comp_bundesliga_de", "france": "comp_ligue_1_fr"}
SEASON = "2026/27"
CSV = Path("data/openfoot_results.csv")
OFFLINE = "--offline" in sys.argv


def key():
    k = os.environ.get("OF_KEY")
    if not k and Path(".env").exists():
        for l in Path(".env").read_text().splitlines():
            if l.startswith("OF_KEY="):
                k = l.split("=", 1)[1].strip()
    return k


def api(path):
    r = urllib.request.Request(BASE + path, headers={"Authorization": "Bearer " + key()})
    with urllib.request.urlopen(r, timeout=40) as f:
        return json.loads(f.read().decode("utf-8"))   # décodage UTF-8 explicite : pas de noms mal encodés


def fetch(comp, status, season=None):
    out, cur = [], None
    while True:
        q = f"/matches?competition={comp}&status={status}&limit=100" + (f"&season={season}" if season else "")
        if cur:
            q += f"&cursor={cur}"
        d = api(q)
        out += d["data"]
        cur = d["meta"]["pagination"].get("next_cursor")
        if not cur:
            return out


def refresh_results():
    old = pd.read_csv(CSV, parse_dates=["date"]) if CSV.exists() else pd.DataFrame()
    rows = []
    for lg, comp in COMPS.items():
        for m in fetch(comp, "finished", SEASON):
            s = m["score"]
            if s["home"] is None:
                continue
            h, a = m["homeTeam"]["name"], m["awayTeam"]["name"]
            rows.append(dict(date=m["kickoffAt"][:10], league=lg, home=h, away=a, hg=s["home"], ag=s["away"],
                             hn=norm_team(h), an=norm_team(a)))
        print(f"  {lg}: ok")
    new = pd.DataFrame(rows)
    new["date"] = pd.to_datetime(new.date)
    allr = pd.concat([old, new]).drop_duplicates(["league", "hn", "an", "date"], keep="last")
    allr.sort_values("date").to_csv(CSV, index=False)
    print(f"OpenFoot : {len(new)} résultats récupérés, {len(allr)} au total")


def upcoming(days=21):
    """Matchs à venir (OpenFoot, statut 'scheduled'). Vide si le statut est refusé."""
    rows = []
    for lg, comp in COMPS.items():
        for status in ("scheduled", "upcoming", "not_started"):
            try:
                ms = fetch(comp, status)
                break
            except urllib.error.HTTPError:
                ms = None
        if not ms:
            continue
        for m in ms:
            d = pd.Timestamp(m["kickoffAt"][:10])
            if pd.Timestamp(date.today()) <= d <= pd.Timestamp(date.today() + timedelta(days=days)):
                rows.append(dict(date=d, league=lg, home=m["homeTeam"]["name"], away=m["awayTeam"]["name"],
                                 kickoff=m["kickoffAt"]))
    return pd.DataFrame(rows)


def _uk_to_utc(d, t):
    """Heure de football-data.co.uk (heure de Londres) -> ISO UTC."""
    try:
        from zoneinfo import ZoneInfo
        hh, mm = map(int, str(t).split(":"))
        ts = pd.Timestamp(d.date()).replace(hour=hh, minute=mm).tz_localize(ZoneInfo("Europe/London"))
        return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def main():
    subprocess.run([sys.executable, "download_data.py"], check=False)   # openfootball + sélections (GitHub)
    if not OFFLINE:
        import market_data
        market_data.download("data")          # tirs, corners, cotes (football-data.co.uk)
    if not OFFLINE:
        if not key():
            sys.exit("OF_KEY absente : ajoute-la dans les secrets du dépôt (ou utilise --offline).")
        refresh_results()
    import predict
    from data_quality import load_clean, sanity
    clubs, rep = load_clean("data")
    q = ["# Contrôle qualité", f"Date : {date.today()}"]
    for k, v in rep.items():
        if isinstance(v, dict):
            div = v.get("divergents")
            q.append(f"- {k}: " + ", ".join(f"{a}={b}" for a, b in v.items() if a != "divergents") +
                     f", divergents={0 if div is None else len(div)}")
        else:
            q.append(f"- {k}: {v}")
    for k, v in sanity(clubs).items():
        q.append(f"- {k}: {len(v)}")
    predict.train()
    store = __import__("pickle").loads(predict.PKL.read_bytes())
    fx = pd.DataFrame() if OFFLINE else upcoming()
    if fx.empty:      # repli : calendrier des données open source
        f = store["fixtures"]
        f = f[(f.date >= pd.Timestamp(date.today())) & (f.date <= pd.Timestamp(date.today() + timedelta(days=21)))]
        fx = f[["date", "league", "home_raw", "away_raw"]].rename(columns={"home_raw": "home", "away_raw": "away"})
        from market_data import _read, CODES, name_map, load_fd   # + calendrier football-data (5 ligues)
        fdp = Path("data/fd/fixtures.csv")
        if fdp.exists():
            g = _read(fdp)
            g["league"] = g.Div.map({v: k for k, v in CODES.items()})
            g = g.dropna(subset=["league", "date"])
            g = g[(g.date >= pd.Timestamp(date.today())) & (g.date <= pd.Timestamp(date.today() + timedelta(days=21)))]
            mp = name_map(load_fd("data"), clubs)
            g["home"] = [mp.get((l, t), t) for l, t in zip(g.league, g.HomeTeam.str.strip())]
            g["away"] = [mp.get((l, t), t) for l, t in zip(g.league, g.AwayTeam.str.strip())]
            fx["k"] = [(l, norm_team(h), norm_team(a)) for l, h, a in zip(fx.league, fx.home, fx.away)]
            g["k"] = [(l, norm_team(h), norm_team(a)) for l, h, a in zip(g.league, g.home, g.away)]
            g["kickoff"] = [_uk_to_utc(d, t) for d, t in zip(g.date, g.get("Time", pd.Series([None] * len(g))))]
            fx = pd.concat([fx, g[~g.k.isin(set(fx.k))][["date", "league", "home", "away", "kickoff", "k"]]]).drop(columns="k")
    out = []
    for r in fx.sort_values("date").itertuples():
        mdl = store["models"].get(r.league)
        if mdl is None:
            continue
        h, a = norm_team(r.home), norm_team(r.away)
        if h not in mdl._idx or a not in mdl._idx:
            continue
        p = mdl.predict(h, a, False, predict.miss_for(store, r.league, h, a))
        out.append(dict(date=r.date.date(), league=r.league, home=r.home, away=r.away, hn=h, an=a,
                        p_home=round(p["p_home"], 3), p_draw=round(p["p_draw"], 3), p_away=round(p["p_away"], 3),
                        p_over25=round(p["p_over_2.5"], 3), p_btts=round(p["p_btts"], 3),
                        xg_home=round(p["xg_home"], 2), xg_away=round(p["xg_away"], 2), top_score=p["top_scores"][0][0]))
    Path("predictions").mkdir(exist_ok=True)
    out = pd.DataFrame(out)
    from market_data import upcoming_market
    mk = upcoming_market(clubs, "data")
    if len(out) and len(mk):    # probabilités du marché et écart avec le modèle (en points)
        out = out.merge(mk.rename(columns={"home": "hn", "away": "an"}), on=["league", "hn", "an"], how="left")
        for s_, m_ in (("p_home", "m_home"), ("p_draw", "m_draw"), ("p_away", "m_away")):
            out[m_] = out[m_].round(3)
            out["ecart_" + s_[2:]] = (out[s_] - out[m_]).round(3)
    out.drop(columns=["hn", "an"], errors="ignore").to_csv("predictions/latest.csv", index=False)
    import site_export
    site_export.export(store, fx, mk, clubs, predict.miss_for)
    Path("predictions/quality.md").write_text("\n".join(q) + "\n", encoding="utf-8")
    print(f"{len(out)} prédictions écrites dans predictions/latest.csv")


if __name__ == "__main__":
    main()
