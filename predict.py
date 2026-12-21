"""Entraîne le modèle final sur TOUTES les données puis prédit.

  python predict.py train
  python predict.py match england "Arsenal" "Chelsea"
  python predict.py match international "France" "Brazil" --neutral
  python predict.py fixtures england 10        # les 10 prochains matchs non joués
  python predict.py ranking italy 10           # top 10 des équipes (force du modèle)

Championnats : england, deutschland, espana, italy, international
"""
import difflib
import pickle
import sys
from pathlib import Path

import pandas as pd

from epl_enriched import current_absence, enrich_epl
from foot_model import DixonColes, load_clubs, load_international, norm_team
from data_quality import load_clean

DATA = "data"
PARAMS = {"club": dict(half_life_days=300, ridge=6), "international": dict(half_life_days=730, ridge=0.3),
          "epl": dict(half_life_days=300, ridge=6, xg_weight=0.5, use_absence=True)}
PKL = Path("models.pkl")
# part de l'xG approché par les tirs (football-data.co.uk) dans la cible, hors Premier League.
# Réglée d'après le backtest de market.py ; 0 = buts seuls.
SHOT_XG_WEIGHT = 0.0


def train():
    clubs, intl = load_clean(DATA)[0], load_international(DATA)
    store = {"models": {}, "fixtures": clubs[clubs.hg.isna()], "trained_on": {}, "absence": {}}
    fpl = Path(DATA) / "fpl"
    if (Path(DATA) / "fd").exists():
        from market_data import attach
        clubs = attach(clubs, DATA)
    for lg, g in clubs.groupby("league"):
        params = dict(PARAMS["club"])
        if SHOT_XG_WEIGHT > 0 and lg != "england" and "hst" in g:
            from market_data import add_shot_xg, fit_shot_xg
            g = add_shot_xg(g, fit_shot_xg(g))
            params["xg_weight"] = SHOT_XG_WEIGHT
        if lg == "england" and fpl.exists():          # Premier League : xG + absents (base FPL)
            g = enrich_epl(g, fpl)
            params = PARAMS["epl"]
            store["absence"] = current_absence(fpl)
            store["fixtures"] = pd.concat([store["fixtures"][store["fixtures"].league != "england"], g[g.hg.isna()]])
        played = g.dropna(subset=["hg"])
        store["models"][lg] = DixonColes(**params).fit(played)
        store["trained_on"][lg] = (len(played), played.date.max().date())
    played = intl.dropna(subset=["hg"])
    store["models"]["international"] = DixonColes(**PARAMS["international"]).fit(played)
    store["trained_on"]["international"] = (len(played), played.date.max().date())
    PKL.write_bytes(pickle.dumps(store))
    for lg, (n, d) in store["trained_on"].items():
        print(f"{lg:<14} {n:>6} matchs, dernier match joué : {d}")


def resolve(model, name, league):
    key = name.lower() if league == "international" else norm_team(name)
    if key in model._idx:
        return key
    close = difflib.get_close_matches(key, model.teams, n=1, cutoff=0.6)
    if not close:
        sys.exit(f"Équipe inconnue : {name}. Exemples : {', '.join(model.teams[:15])}")
    return close[0]


def miss_for(store, lg, home, away):
    ab = store["absence"]
    if lg != "england" or home not in ab or away not in ab:
        return (0.0, 0.0, 0.0, 0.0)
    return (ab[home]["att"], ab[home]["dfn"], ab[away]["att"], ab[away]["dfn"])


def show(home, away, p, store=None, lg=None):
    print(f"\n{home.title()} - {away.title()}   (buts attendus {p['xg_home']:.2f} - {p['xg_away']:.2f})")
    if store and lg == "england" and store["absence"]:
        for t in (home, away):
            if store["absence"].get(t, {}).get("names"):
                print(f"  Absents {t.title()} : " + "; ".join(store["absence"][t]["names"]))
    print(f"  Victoire {home.title():<18}{p['p_home']:6.1%}   (cote juste {1 / p['p_home']:.2f})")
    print(f"  Match nul{'':<18}{p['p_draw']:6.1%}   (cote juste {1 / p['p_draw']:.2f})")
    print(f"  Victoire {away.title():<18}{p['p_away']:6.1%}   (cote juste {1 / p['p_away']:.2f})")
    print(f"  Double chance 1X {p['p_1x']:.1%} | X2 {p['p_x2']:.1%} | 12 {p['p_12']:.1%}")
    print("  Over/Under : " + " | ".join(f"+{l} {p[f'p_over_{l}']:.0%}" for l in (0.5, 1.5, 2.5, 3.5, 4.5)))
    print(f"  Les deux marquent (BTTS) : oui {p['p_btts']:.1%} / non {1 - p['p_btts']:.1%}")
    print(f"  Clean sheet : {home.title()} {p['p_home_clean_sheet']:.1%} | {away.title()} {p['p_away_clean_sheet']:.1%}")
    print("  Scores les plus probables : " + ", ".join(f"{s} ({q:.1%})" for s, q in p["top_scores"]))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        return train()
    if not PKL.exists():
        train()
    store = pickle.loads(PKL.read_bytes())
    lg = sys.argv[2]
    model = store["models"][lg]
    if cmd == "match":
        h, a = resolve(model, sys.argv[3], lg), resolve(model, sys.argv[4], lg)
        show(h, a, model.predict(h, a, "--neutral" in sys.argv, miss_for(store, lg, h, a)), store, lg)
    elif cmd == "fixtures":
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        fx = store["fixtures"]
        fx = fx[fx.league == lg].sort_values("date").head(n)
        rows = []
        for r in fx.itertuples():
            if r.home in model._idx and r.away in model._idx:
                p = model.predict(r.home, r.away, False, miss_for(store, lg, r.home, r.away))
                rows.append(dict(date=r.date.date(), match=f"{r.home_raw} - {r.away_raw}", **{
                    "1": f"{p['p_home']:.0%}", "N": f"{p['p_draw']:.0%}", "2": f"{p['p_away']:.0%}",
                    "O2.5": f"{p['p_over_2.5']:.0%}", "BTTS": f"{p['p_btts']:.0%}",
                    "score": p["top_scores"][0][0]}))
        print(pd.DataFrame(rows).to_string(index=False))
    elif cmd == "ranking":
        print(model.rankings().head(int(sys.argv[3]) if len(sys.argv) > 3 else 10).round(2).to_string())


if __name__ == "__main__":
    main()
