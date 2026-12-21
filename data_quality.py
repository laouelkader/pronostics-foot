"""Nettoyage, fusion et recoupement des données.

1. Fusionne les résultats récents (data/recent_results.csv, source footballwebpages) dans la base openfootball.
2. Recoupe les deux sources sur les matchs communs (openfootball vs footballwebpages).
3. Recoupe la Premier League avec une troisième source indépendante (scores FPL, 2022-2027).
4. Détecte doublons, scores aberrants, matchs perdus sur tapis vert (exclus de l'entraînement).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from foot_model import load_clubs, norm_team


def season_of(ts):
    return ts.year if ts.month >= 7 else ts.year - 1


def load_recent(path):
    r = pd.read_csv(path)
    r["date"] = pd.to_datetime(r.date, format="%d/%m/%Y")
    r["home_raw"], r["away_raw"] = r.home, r.away
    r["home"], r["away"] = r.home.map(norm_team), r.away.map(norm_team)
    r["neutral"], r["weight_type"], r["awarded"] = False, 1.0, False
    r["season"] = r.date.map(season_of)
    return r


def load_clean(data_dir="data", verbose=True):
    clubs = load_clubs(data_dir)
    clubs["season"] = clubs.date.map(season_of)
    rep = {}
    path = Path(data_dir) / "recent_results.csv"
    if not path.exists():
        return clubs, rep
    rec = load_recent(path)
    key = ["league", "season", "home", "away"]
    played = clubs.dropna(subset=["hg"])
    both = rec.merge(played[key + ["hg", "ag"]], on=key, suffixes=("", "_of"))
    agree = (both.hg == both.hg_of) & (both.ag == both.ag_of)
    rep["recoupement_openfootball_vs_web"] = dict(matchs_communs=len(both), identiques=int(agree.sum()),
                                                  divergents=both[~agree][key + ["hg", "ag", "hg_of", "ag_of"]])
    # conflits -> on écarte le match de l'entraînement (poids 0), on ne tranche pas au hasard
    conflict_keys = set(map(tuple, both[~agree][key].values))
    new = rec.merge(played[key].assign(_x=1), on=key, how="left")
    new = new[new._x.isna()].drop(columns="_x")
    # on retire les lignes « à jouer » devenues jouées, puis on ajoute les nouveaux résultats
    clubs = clubs.merge(new[key].assign(_n=1), on=key, how="left")
    clubs = clubs[~(clubs._n.eq(1) & clubs.hg.isna())].drop(columns="_n")
    clubs = pd.concat([clubs, new.drop(columns=["source"])], ignore_index=True)
    for k in conflict_keys:
        m = (clubs.league == k[0]) & (clubs.season == k[1]) & (clubs.home == k[2]) & (clubs.away == k[3])
        clubs.loc[m, "weight_type"] = 0.0
    rep["nouveaux_matchs_ajoutes"] = len(new)
    clubs = merge_openfoot(clubs, data_dir, rep)
    return clubs.sort_values("date").reset_index(drop=True), rep


def merge_openfoot(clubs, data_dir, rep):
    """OpenFoot API (FotMob) : 3e source. Recoupe avec la base, ajoute les matchs manquants (dont la Ligue 1)."""
    p = Path(data_dir) / "openfoot_results.csv"
    if not p.exists():
        return clubs
    o = pd.read_csv(p, parse_dates=["date"])
    o = o.rename(columns={"home": "home_raw", "away": "away_raw", "hn": "home", "an": "away"})
    o["season"] = o.date.map(season_of)
    o["neutral"], o["weight_type"], o["awarded"] = False, 1.0, False
    key = ["league", "season", "home", "away"]
    ex = clubs.dropna(subset=["hg"])[key + ["hg", "ag"]].drop_duplicates(key)
    m = o.merge(ex, on=key, suffixes=("", "_b"))
    same = (m.hg == m.hg_b) & (m.ag == m.ag_b)
    rep["recoupement_openfoot_vs_base"] = dict(communs=len(m), identiques=int(same.sum()),
                                               divergents=m[~same][key + ["hg", "ag", "hg_b", "ag_b"]])
    bad = set(map(tuple, m[~same][key].values))
    new = o.merge(ex[key].assign(_x=1), on=key, how="left")
    new = new[new._x.isna()].drop(columns="_x")
    clubs = clubs.merge(new[key].assign(_n=1), on=key, how="left")
    clubs = clubs[~(clubs._n.eq(1) & clubs.hg.isna())].drop(columns="_n")
    clubs = pd.concat([clubs, new], ignore_index=True)
    for k in bad:   # désaccord entre sources : le match ne sert pas à l'entraînement
        mk = (clubs.league == k[0]) & (clubs.season == k[1]) & (clubs.home == k[2]) & (clubs.away == k[3])
        clubs.loc[mk, "weight_type"] = 0.0
    rep["openfoot_ajoutes"] = new.groupby("league").size().to_dict()
    return clubs.sort_values("date").reset_index(drop=True)


def sanity(clubs):
    p = clubs.dropna(subset=["hg"])
    out = {}
    out["doublons_meme_saison"] = p[p.duplicated(["league", "season", "home", "away"], keep=False)
                                    & (p.season != 2019)][["date", "league", "home", "away", "hg", "ag"]]
    out["scores_aberrants(>=10 buts)"] = p[(p.hg + p.ag >= 10) | (p.hg < 0) | (p.ag < 0)][["date", "home", "away", "hg", "ag"]]
    out["tapis_vert"] = p[p.awarded.fillna(False).astype(bool)][["date", "league", "home", "away", "hg", "ag"]]
    out["equipe_contre_elle_meme"] = p[p.home == p.away]
    return out


def check_against_fpl(clubs, fpl_dir):
    """Recoupe les scores de Premier League avec ceux de la base FPL (source indépendante)."""
    from epl_enriched import build_team_matches
    tm = build_team_matches(fpl_dir)
    h = tm[tm.is_home.astype(bool)][["season", "team", "opp", "h_score", "a_score"]].rename(columns={"team": "home", "opp": "away"})
    e = clubs[(clubs.league == "england")].dropna(subset=["hg"])
    m = e.merge(h, on=["season", "home", "away"], how="inner")
    bad = m[(m.hg != m.h_score) | (m.ag != m.a_score)]
    return len(m), bad[["date", "home", "away", "hg", "ag", "h_score", "a_score"]]


def table(clubs, league, upto):
    p = clubs[(clubs.league == league) & (clubs.date <= upto) & (clubs.season == 2026)].dropna(subset=["hg"])
    rows = []
    for t in sorted(set(p.home) | set(p.away)):
        h, a = p[p.home == t], p[p.away == t]
        gf, ga = h.hg.sum() + a.ag.sum(), h.ag.sum() + a.hg.sum()
        w = (h.hg > h.ag).sum() + (a.ag > a.hg).sum()
        d = (h.hg == h.ag).sum() + (a.ag == a.hg).sum()
        rows.append(dict(team=t, P=len(h) + len(a), W=w, D=d, L=len(h) + len(a) - w - d, GF=gf, GA=ga, Pts=3 * w + d))
    return pd.DataFrame(rows).sort_values(["Pts", "GF"], ascending=False).reset_index(drop=True)
