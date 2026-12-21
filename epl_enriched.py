"""Base enrichie Premier League à partir de la Fantasy Premier League (vaastav, GitHub) :
xG, cartons, et taux d'absence (joueurs importants qui n'ont pas joué).

Pour chaque match et chaque équipe on calcule, sur les 10 derniers matchs de l'équipe :
  att_miss : part de la production offensive (xG+xA) portée par les joueurs ABSENTS ce jour-là
  def_miss : part des minutes des défenseurs/gardiens portée par les joueurs ABSENTS ce jour-là
"""
from pathlib import Path

import numpy as np
import pandas as pd

from foot_model import norm_team

SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]  # xG disponible depuis 2022-23
WINDOW = 10


def _season_of(ts):
    return ts.year if ts.month >= 7 else ts.year - 1


def load_player_matches(fpl_dir):
    frames = []
    for s in SEASONS:
        p = Path(fpl_dir) / s / "gws" / "merged_gw.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p, on_bad_lines="skip", low_memory=False)
        g["season"] = int(s[:4])
        frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g["date"] = pd.to_datetime(g.kickoff_time, utc=True).dt.tz_localize(None).dt.normalize()
    g["team_n"] = g.team.map(norm_team)
    g["xgi"] = g.expected_goal_involvements.astype(float)
    return g


def _miss_features(sub):
    """sub : lignes joueur-match d'UNE équipe sur UNE saison -> att_miss, def_miss par match."""
    fx = sub.groupby("fixture").date.min().sort_values().index.tolist()
    mins = sub.pivot_table(index="element", columns="fixture", values="minutes", aggfunc="sum").reindex(columns=fx)
    xgi = sub.pivot_table(index="element", columns="fixture", values="xgi", aggfunc="sum").reindex(columns=fx).fillna(0)
    pos = sub.groupby("element").position.first().reindex(mins.index)
    isdef = pos.isin(["DEF", "GK"]).to_numpy()
    M, X = mins.fillna(-1).to_numpy(), xgi.to_numpy()   # -1 = pas de ligne ce jour-là (pas dans l'effectif)
    out = {}
    for k, f in enumerate(fx):
        if k < 5:
            out[f] = (0.0, 0.0)
            continue
        lo = max(0, k - WINDOW)
        hist_x = X[:, lo:k].sum(1)
        hist_m = np.clip(M[:, lo:k], 0, None).sum(1)
        absent = M[:, k] == 0                       # dans l'effectif mais 0 minute
        tx = hist_x.sum()
        att = hist_x[absent].sum() / tx if tx > 0 else 0.0
        dm = hist_m[isdef].sum()
        dfn = hist_m[absent & isdef].sum() / dm if dm > 0 else 0.0
        out[f] = (att, dfn)
    return out


def build_team_matches(fpl_dir):
    g = load_player_matches(fpl_dir)
    pair = g.groupby(["season", "fixture"]).team_n.agg(lambda x: sorted(set(x)))
    g["opp_n"] = [next((t for t in pair[(s, f)] if t != me), None) for s, f, me in zip(g.season, g.fixture, g.team_n)]
    rows = []
    for (season, team), sub in g.groupby(["season", "team_n"]):
        feats = _miss_features(sub)
        agg = sub.groupby("fixture").agg(
            date=("date", "min"), opp=("opp_n", "first"), is_home=("was_home", "first"),
            xg=("expected_goals", "sum"), yellow=("yellow_cards", "sum"), red=("red_cards", "sum"),
            h_score=("team_h_score", "first"), a_score=("team_a_score", "first")).reset_index()
        agg["season"], agg["team"] = season, team
        agg["att_miss"] = agg.fixture.map(lambda f: feats[f][0])
        agg["def_miss"] = agg.fixture.map(lambda f: feats[f][1])
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def enrich_epl(epl: pd.DataFrame, fpl_dir) -> pd.DataFrame:
    """Ajoute à la table des matchs EPL (openfootball) les colonnes xG / cartons / absents,
    et complète les scores récents manquants avec ceux de la FPL."""
    tm = build_team_matches(fpl_dir)
    h = tm[tm.is_home.astype(bool)].rename(columns={
        "team": "home", "opp": "away", "xg": "hxg", "yellow": "hyc", "red": "hrc",
        "att_miss": "hm_att", "def_miss": "hm_def"})
    a = tm[~tm.is_home.astype(bool)].rename(columns={
        "team": "away", "opp": "home", "xg": "axg", "yellow": "ayc", "red": "arc",
        "att_miss": "am_att", "def_miss": "am_def"})
    keep_h = ["season", "home", "away", "date", "hxg", "hyc", "hrc", "hm_att", "hm_def", "h_score", "a_score"]
    keep_a = ["season", "home", "away", "axg", "ayc", "arc", "am_att", "am_def"]
    m = h[keep_h].merge(a[keep_a], on=["season", "home", "away"], how="inner").rename(columns={"date": "fpl_date"})
    epl = epl.copy()
    epl["season"] = epl.date.map(_season_of)
    out = epl.merge(m, on=["season", "home", "away"], how="outer", suffixes=("", "_f"))
    # matchs joués d'après la FPL mais pas encore dans openfootball
    new = out.hg.isna() & out.h_score.notna()
    out.loc[new, "hg"], out.loc[new, "ag"] = out.loc[new, "h_score"], out.loc[new, "a_score"]
    out.loc[new & out.date.isna(), "date"] = out.loc[new & out.date.isna(), "fpl_date"]
    out["league"] = "england"
    out["neutral"] = False
    out["weight_type"] = 1.0
    out["home_raw"] = out.home_raw.fillna(out.home)
    out["away_raw"] = out.away_raw.fillna(out.away)
    for c in ["hm_att", "am_att", "hm_def", "am_def"]:
        out[c] = out[c].fillna(0.0)
    return out.drop(columns=["h_score", "a_score", "fpl_date"]).sort_values("date").reset_index(drop=True)


def _expired(news, season_start, today):
    """« Suspended until 5 Dec », « Expected back 21 Nov » : la date est-elle déjà passée ?"""
    import re
    m = re.search(r"(?:until|back)\s+(\d{1,2})\s+([A-Z][a-z]{2})", str(news))
    if not m:
        return False
    mon = {k: i for i, k in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}.get(m.group(2))
    if not mon:
        return False
    year = season_start if mon >= 7 else season_start + 1
    return pd.Timestamp(year=year, month=mon, day=int(m.group(1))) < today


def current_absence(fpl_dir, season="2026-27", today=None):
    """Absences ACTUELLES par équipe (blessés, suspendus, indisponibles) d'après l'état FPL le plus récent.
    Même définition que pour l'entraînement : part de la production offensive / des minutes défensives
    des 10 derniers matchs portée par les joueurs indisponibles (pondérée par la probabilité d'absence).
    """
    d = Path(fpl_dir) / season
    pr = pd.read_csv(d / "players_raw.csv", low_memory=False)
    teams = pd.read_csv(d / "teams.csv").set_index("id").name.map(norm_team).to_dict()
    pr["team_n"] = pr.team.map(teams)
    pr["pos"] = pr.element_type.map({1: "GK", 2: "DEF", 3: "MID", 4: "FWD"})
    chance = pr.chance_of_playing_next_round.astype(float)
    # probabilité d'être absent : 1 - chance ; sans info -> indisponible (i/s/u/n) ou 50 % (douteux)
    pr["p_out"] = np.where(chance.notna(), 1 - chance / 100,
                           np.where(pr.status.isin(["i", "s", "u", "n"]), 1.0, np.where(pr.status == "d", 0.5, 0.0)))
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    exp = pr.news.map(lambda n: _expired(n, int(season[:4]), today))
    pr.loc[exp, "p_out"] = 0.0          # date de retour dépassée -> on suppose le joueur revenu
    g = load_player_matches(fpl_dir)
    g = g[g.season == int(season[:4])]
    res = {}
    for team, sub in g.groupby("team_n"):
        fx = sub.groupby("fixture").date.min().sort_values().index[-WINDOW:]
        w = sub[sub.fixture.isin(fx)]
        contrib = w.groupby("element").xgi.sum()
        mins = w.groupby("element").minutes.sum()
        info = pr[pr.team_n == team].set_index("id")
        out = info.p_out.reindex(contrib.index).fillna(0.0)
        att = float((out * contrib).sum() / contrib.sum()) if contrib.sum() > 0 else 0.0
        isdef = info.pos.reindex(mins.index).isin(["DEF", "GK"])
        dm = mins[isdef].sum()
        dfn = float((out[isdef] * mins[isdef]).sum() / dm) if dm > 0 else 0.0
        names = []
        for el, po in out[out > 0.4].items():
            imp = max(contrib.get(el, 0) / max(contrib.sum(), 1e-9), mins.get(el, 0) / max(mins.sum(), 1e-9))
            if imp > 0.03:
                names.append((imp, f"{info.web_name.get(el, el)} ({info.news.get(el, '') or info.status.get(el, '')})"))
        res[team] = dict(att=att, dfn=dfn, names=[n for _, n in sorted(names, reverse=True)[:4]])
    return res
