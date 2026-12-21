"""Le modèle face aux bookmakers + apport des tirs, sur les 5 grands championnats.

Backtest glissant (réentraînement tous les 28 jours avec le seul passé), puis sur les MÊMES matchs :
  1. buts seuls  vs  buts + xG approché par les tirs (et vrai xG + absences pour la Premier League)
  2. le meilleur modèle  vs  les cotes de clôture sans marge (Pinnacle, sinon moyenne du marché)
  3. mélange modèle/marché : si un peu de modèle améliore le marché, le modèle apporte une information
  4. simulation de paris « value » (mise fixe) aux meilleures cotes disponibles
Usage : python market.py [début=2024-08-01]   -> predictions/market_report.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import rolling
from data_quality import load_clean
from market_data import add_shot_xg, attach, fit_shot_xg, market_probs

START = sys.argv[1] if len(sys.argv) > 1 else "2024-08-01"
BASE = dict(half_life_days=300, ridge=6)


def prepare(data_dir="data"):
    clubs, rep = load_clean(data_dir, verbose=False)
    clubs = attach(clubs, data_dir, rep)
    fpl = Path(data_dir) / "fpl"
    parts = []
    for lg, g in clubs.groupby("league"):
        if lg == "england" and fpl.exists():
            from epl_enriched import enrich_epl
            g = enrich_epl(g, fpl)                    # garde les colonnes tirs / cotes
        parts.append(g)
    clubs = pd.concat(parts, ignore_index=True)
    for c in ["hm_att", "am_att", "hm_def", "am_def"]:
        clubs[c] = clubs[c].fillna(0.0) if c in clubs else 0.0
    return clubs, rep


def run(clubs, variant, start, end):
    out = []
    for lg, g in clubs.groupby("league"):
        if g.date.min() > pd.Timestamp(start) - pd.Timedelta(days=365):
            continue                                   # pas assez d'historique avant la période de test
        params = dict(BASE)
        if variant != "buts":
            coefs = fit_shot_xg(g[g.date < start])     # coefficients appris sur le passé seulement
            g = add_shot_xg(g, coefs)
            params["xg_weight"] = variant
            if lg == "england" and g.hm_att.abs().sum() > 0:
                params["use_absence"] = True
        r = rolling(g, start, end, 28, **params)
        r["league"] = lg
        out.append(r)
    return pd.concat(out, ignore_index=True)


def ll3(P, k):
    return -np.log(np.clip(P[np.arange(len(k)), k], 1e-12, None))


def main():
    clubs, rep = prepare()
    end = clubs.dropna(subset=["hg"]).date.max() + pd.Timedelta(days=1)
    variants = {"buts": "buts seuls", 0.3: "buts + 30 % xG/tirs", 0.5: "buts + 50 % xG/tirs"}
    res = {v: run(clubs, v, START, end) for v in variants}
    key = ["league", "date", "home", "away"]
    ref = res["buts"]
    k_of = lambda r: np.where(r.hg > r.ag, 0, np.where(r.hg == r.ag, 1, 2))
    L = [f"# Le modèle face au marché — backtest du {START} au {end.date()}", "",
         f"Recoupement football-data.co.uk : {rep.get('recoupement_footballdata_vs_base', {}).get('identiques')} scores identiques "
         f"sur {rep.get('recoupement_footballdata_vs_base', {}).get('communs')} communs ; matchs avec tirs : {rep.get('matchs_avec_tirs')}, "
         f"avec cotes : {rep.get('matchs_avec_cotes')}.", "", "## 1. Apport des tirs (mêmes matchs)", "",
         "| Variante | Matchs | Log-loss 1X2 | Précision | Écart vs buts seuls |", "|---|---|---|---|---|"]
    best_v, best_ll = "buts", None
    for v, lab in variants.items():
        r = res[v].merge(ref[key], on=key)
        k = k_of(r)
        ll = ll3(r[["p1", "px", "p2"]].to_numpy(), k)
        rr = ref.merge(r[key], on=key)
        d = ll - ll3(rr[["p1", "px", "p2"]].to_numpy(), k_of(rr))
        acc = (r[["p1", "px", "p2"]].to_numpy().argmax(1) == k).mean()
        L.append(f"| {lab} | {len(r)} | {ll.mean():.4f} | {acc:.1%} | {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} |")
        if best_ll is None or ll.mean() < best_ll:
            best_v, best_ll = v, ll.mean()
    L += ["", f"Variante retenue : **{variants[best_v]}**.", ""]

    # --- comparaison au marché ---
    r = res[best_v].merge(clubs[key + ["odd_h", "odd_d", "odd_a", "max_h", "max_d", "max_a"]], on=key, how="left")
    r = r.dropna(subset=["odd_h", "odd_d", "odd_a"]).reset_index(drop=True)
    k = k_of(r)
    P = r[["p1", "px", "p2"]].to_numpy()
    M = market_probs(r[["odd_h", "odd_d", "odd_a"]].to_numpy())
    ok = ~np.isnan(M).any(1)
    r, P, M, k = r[ok].reset_index(drop=True), P[ok], M[ok], k[ok]
    llm, llk = ll3(P, k), ll3(M, k)
    d = llm - llk
    L += ["## 2. Modèle contre cotes de clôture (sans marge)", "",
          "| Ligue | Matchs | Log-loss modèle | Log-loss marché | Précision modèle | Précision marché |", "|---|---|---|---|---|---|"]
    for lg in sorted(r.league.unique()) + ["TOUT"]:
        m = np.ones(len(r), bool) if lg == "TOUT" else (r.league == lg).to_numpy()
        L.append(f"| {lg} | {m.sum()} | {llm[m].mean():.4f} | {llk[m].mean():.4f} | "
                 f"{(P[m].argmax(1) == k[m]).mean():.1%} | {(M[m].argmax(1) == k[m]).mean():.1%} |")
    L += ["", f"Écart de log-loss modèle − marché : {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} "
          "(positif = le marché est meilleur).", ""]

    # --- mélange : le modèle ajoute-t-il de l'information au marché ? (poids choisi sur la 1re moitié) ---
    half = len(r) // 2
    order = np.argsort(r.date.to_numpy(), kind="stable")
    a, b = order[:half], order[half:]
    ws = np.linspace(0, 1, 21)
    best_w = min(ws, key=lambda w: ll3(w * P[a] + (1 - w) * M[a], k[a]).mean())
    mix = ll3(best_w * P[b] + (1 - best_w) * M[b], k[b])
    L += ["## 3. Mélange modèle + marché", "",
          f"Poids du modèle choisi sur la 1re moitié : {best_w:.2f}. Sur la 2e moitié ({len(b)} matchs) : "
          f"marché seul {llk[b].mean():.4f}, mélange {mix.mean():.4f} "
          f"({(mix - llk[b]).mean():+.4f} ± {(mix - llk[b]).std() / np.sqrt(len(b)):.4f}).",
          "Un poids proche de 0 signifie que le modèle n'apporte rien que les cotes ne savent déjà.", ""]

    # --- paris value simulés, mise fixe de 1 ---
    best_odds = r[["max_h", "max_d", "max_a"]].to_numpy()
    best_odds = np.where(np.isnan(best_odds), r[["odd_h", "odd_d", "odd_a"]].to_numpy(), best_odds)
    L += ["## 4. Paris « value » simulés (mise fixe, meilleure cote du marché)", "",
          "| Seuil d'avantage | Paris | Gain moyen par pari | Erreur type |", "|---|---|---|---|"]
    for edge in (0.0, 0.05, 0.10, 0.20):
        ev = P * best_odds - 1
        pick = ev.argmax(1)
        bet = ev[np.arange(len(r)), pick] > edge
        prof = np.where(pick == k, best_odds[np.arange(len(r)), pick] - 1, -1.0)[bet]
        if len(prof):
            L.append(f"| {edge:.0%} | {len(prof)} | {prof.mean():+.1%} | {prof.std() / np.sqrt(len(prof)):.1%} |")
    L += ["", "Les meilleures cotes du marché sont optimistes (on ne les obtient pas toujours) et un résultat "
          "dans les ±2 erreurs types n'est pas distinguable de zéro.", ""]
    Path("predictions").mkdir(exist_ok=True)
    Path("predictions/market_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return best_v


if __name__ == "__main__":
    main()
