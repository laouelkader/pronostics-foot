"""Backtest honnête : réglage sur une période de validation, test sur des matchs plus récents.
Usage : python evaluate.py [dossier_data]
"""
import itertools
import sys

import numpy as np
import pandas as pd

from foot_model import DixonColes, evaluate, load_clubs, load_international
from data_quality import load_clean

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"


def pooled(groups, train_end, test_end, **params):
    """Évalue chaque groupe (championnat) puis agrège pondéré par le nb de matchs."""
    res = [evaluate(g, train_end, test_end, **params) for g in groups]
    n = sum(r["n"] for r in res)
    agg = {k: sum(r[k] * r["n"] for r in res) / n for k in res[0]
           if k not in ("n", "probs", "outcomes") and np.isfinite(res[0][k])}
    agg["n"] = n
    agg["probs"] = np.vstack([r["probs"] for r in res])
    agg["outcomes"] = np.concatenate([r["outcomes"] for r in res])
    return agg


def tune(groups, val_start, val_end, halves, ridges):
    best = None
    print(f"  {'demi-vie':>9} {'ridge':>6} {'logloss 1X2':>12}")
    for hl, rg in itertools.product(halves, ridges):
        r = pooled(groups, val_start, val_end, half_life_days=hl, ridge=rg)
        print(f"  {hl:>9} {rg:>6} {r['logloss_1x2']:>12.4f}")
        if best is None or r["logloss_1x2"] < best[0]:
            best = (r["logloss_1x2"], hl, rg)
    return best[1], best[2]


def report(name, r):
    print(f"\n=== {name} — {r['n']} matchs jamais vus ===")
    rows = [("1X2 log-loss", r["logloss_1x2"], r["logloss_1x2_baseline"]),
            ("1X2 Brier", r["brier_1x2"], r["brier_1x2_baseline"]),
            ("Over 2.5 log-loss", r["logloss_over25"], r["logloss_over25_baseline"]),
            ("BTTS log-loss", r["logloss_btts"], r["logloss_btts_baseline"])]
    print(f"  {'métrique':<20}{'modèle':>9}{'baseline':>10}   (plus bas = mieux)")
    for lab, a, b in rows:
        print(f"  {lab:<20}{a:>9.4f}{b:>10.4f}")
    print(f"  Précision du pronostic 1X2 : {r['accuracy_1x2']:.1%}   | rho={r['rho']:.3f}  avantage domicile={r['home_adv']:.3f}")
    # calibration : quand le modèle dit ~X %, ça arrive combien de fois ?
    p = np.concatenate([r["probs"][:, 0], r["probs"][:, 1], r["probs"][:, 2]])
    y = np.concatenate([(r["outcomes"] == k) for k in range(3)]).astype(float)
    bins = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0])
    print("  Calibration (proba annoncée -> fréquence réelle) :")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() >= 20:
            print(f"    {lo:>4.0%}-{hi:<4.0%} annoncé {p[m].mean():5.1%}  réel {y[m].mean():5.1%}  (n={m.sum()})")


if __name__ == "__main__":
    clubs = load_clean(DATA)[0]
    clubs = clubs[clubs.date < "2026-12-22"]
    # une ligue sans historique avant la période de test (Ligue 1 : saison 2026-27 seule) ne peut pas être évaluée hors-échantillon
    cl_groups = [g for _, g in clubs.groupby("league") if g.date.min() < pd.Timestamp("2026-01-15")]
    print("CLUBS — réglage sur 15/01/2026 -> 30/06/2026")
    hl, rg = tune(cl_groups, "2026-01-15", "2026-07-01", [200, 300, 500, 1000], [2, 6, 12, 25])
    print(f"  -> choisi : demi-vie={hl}, ridge={rg}")
    report(f"CLUBS (Premier League, Bundesliga, Liga, Serie A) saison 2026-27 (août à décembre 2026)",
           pooled(cl_groups, "2026-08-01", None, half_life_days=hl, ridge=rg))

    intl = load_international(DATA)
    print("\nSÉLECTIONS — réglage sur 01/06/2025 -> 31/05/2026")
    hl, rg = tune([intl], "2025-06-01", "2026-06-01", [730, 1460, 2500, np.inf], [0.2, 0.5, 1, 2])
    print(f"  -> choisi : demi-vie={hl}, ridge={rg}")
    report("SÉLECTIONS depuis le 01/06/2026 (Coupe du monde incluse)",
           pooled([intl], "2026-06-01", None, half_life_days=hl, ridge=rg))
