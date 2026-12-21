"""Exporte tout ce que le site affiche dans site/data/matches.json (et tient l'historique des pronostics).

Pour chaque match à venir : 1X2, double chance, over/under, BTTS, clean sheets, buts par équipe,
matrice des scores 0-5, scores probables, probabilités du marché, forme récente, absents et
buteurs probables (Premier League, base FPL). Le site est statique : il lit seulement ce fichier.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LEAGUES = {"england": "Premier League", "espana": "LaLiga", "italy": "Serie A",
           "deutschland": "Bundesliga", "france": "Ligue 1"}
HIST = Path("predictions/history.csv")


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def season_now(clubs):
    d = clubs.dropna(subset=["hg"]).date.max()
    return d.year if d.month >= 7 else d.year - 1


def form(played, team, n=5):
    """5 derniers matchs d'une équipe : V/N/D, score, adversaire."""
    m = played[(played.home == team) | (played.away == team)].sort_values("date").tail(n)
    out = []
    for r in m.itertuples():
        home = r.home == team
        gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
        res = "V" if gf > ga else ("N" if gf == ga else "D")
        out.append(dict(d=str(r.date.date()), opp=nice(r.away_raw if home else r.home_raw), dom=home,
                        s=f"{int(gf)}-{int(ga)}", r=res))
    return out


def standings(played, season):
    p = played[played.season == season]
    names = {}
    for r in p.itertuples():
        names[r.home], names[r.away] = r.home_raw, r.away_raw
    rows = []
    for t in sorted(set(p.home) | set(p.away)):
        h, a = p[p.home == t], p[p.away == t]
        gf, ga = int(h.hg.sum() + a.ag.sum()), int(h.ag.sum() + a.hg.sum())
        w = int((h.hg > h.ag).sum() + (a.ag > a.hg).sum())
        d = int((h.hg == h.ag).sum() + (a.ag == a.hg).sum())
        n = len(h) + len(a)
        rows.append(dict(team=nice(names[t]), key=t, j=n, v=w, n=d, d=n - w - d, bp=gf, bc=ga, pts=3 * w + d))
    rows.sort(key=lambda r: (-r["pts"], -(r["bp"] - r["bc"]), -r["bp"]))
    return rows


def scorers(fpl_dir, season="2026-27", window=10):
    """Part de l'xG récent de l'équipe portée par chaque joueur, et sa probabilité d'être absent."""
    try:
        from epl_enriched import load_player_matches, _expired
        from foot_model import norm_team
    except Exception:
        return {}
    d = Path(fpl_dir) / season
    if not (d / "players_raw.csv").exists():
        return {}
    pr = pd.read_csv(d / "players_raw.csv", low_memory=False)
    teams = pd.read_csv(d / "teams.csv").set_index("id").name.map(norm_team).to_dict()
    chance = pr.chance_of_playing_next_round.astype(float)
    p_out = np.where(chance.notna(), 1 - chance / 100,
                     np.where(pr.status.isin(["i", "s", "u", "n"]), 1.0, np.where(pr.status == "d", 0.5, 0.0)))
    exp = pr.news.map(lambda n: _expired(n, int(season[:4]), pd.Timestamp.today().normalize()))
    pr["p_out"] = np.where(exp, 0.0, p_out)
    pr["team_n"] = pr.team.map(teams)
    info = pr.set_index("id")
    g = load_player_matches(fpl_dir)
    g = g[g.season == int(season[:4])]
    res = {}
    for team, sub in g.groupby("team_n"):
        fx = sub.groupby("fixture").date.min().sort_values().index[-window:]
        w = sub[sub.fixture.isin(fx)]
        xg = w.groupby("element").expected_goals.sum().astype(float)
        tot = xg.sum()
        if tot <= 0:
            continue
        lst = []
        for el, v in xg.sort_values(ascending=False).head(8).items():
            if el not in info.index or info.at[el, "team_n"] != team:
                continue          # joueur transféré
            lst.append(dict(name=str(info.at[el, "web_name"]), share=float(v / tot), p_out=float(info.at[el, "p_out"])))
        res[team] = lst
    return res


def nice(name):
    import re
    return re.sub(r"^(AFC|FC)\s+|\s+(FC|AFC|CF)$", "", str(name)).strip()


def match_entry(mdl, h, a, miss, league, r, store, played, sc, mk_row):
    from foot_model import markets
    P = mdl.score_matrix(h, a, False, miss)
    lh, la = mdl.expected_goals(h, a, False, miss)
    p = markets(P, lh, la)
    keys = ["p_home", "p_draw", "p_away", "p_1x", "p_x2", "p_12", "p_btts", "p_home_clean_sheet",
            "p_away_clean_sheet", "p_home_win_by_2+", "p_away_win_by_2+"]
    keys += [f"p_over_{l}" for l in (0.5, 1.5, 2.5, 3.5, 4.5)]
    keys += [f"p_{s}_over_{l}" for s in ("home", "away") for l in (0.5, 1.5, 2.5)]
    e = dict(id=re.sub(r"[^a-z0-9]+", "-", f"{league}-{r.date.date()}-{h}-{a}"), league=league, date=str(r.date.date()),
             kickoff=(lambda k: k if isinstance(k, str) else None)(getattr(r, "kickoff", None)),
             home=nice(store["_disp"].get(h, r.home)), away=nice(store["_disp"].get(a, r.away)),
             xg_home=_r(lh, 2), xg_away=_r(la, 2), p={k.replace("p_", "", 1): _r(p[k]) for k in keys},
             top=[[s, _r(q)] for s, q in p["top_scores"]],
             matrix=[[_r(P[i, j], 4) for j in range(6)] for i in range(6)],
             form_home=form(played, h), form_away=form(played, a))
    # nombre total de buts : distribution 0..6+
    g = np.arange(P.shape[0])
    tot = np.add.outer(g, g)
    e["goals"] = [_r(P[tot == k].sum()) for k in range(6)] + [_r(P[tot >= 6].sum())]
    if mk_row is not None:
        e["market"] = dict(home=_r(mk_row.m_home), draw=_r(mk_row.m_draw), away=_r(mk_row.m_away))
    ab = store.get("absence", {}) if league == "england" else {}
    e["absents_home"] = ab.get(h, {}).get("names", [])
    e["absents_away"] = ab.get(a, {}).get("names", [])
    for side, team, lam in (("home", h, lh), ("away", a, la)):
        lst = []
        for pl in sc.get(team, []):
            if pl["p_out"] >= 0.75:
                continue
            q = (1 - pl["p_out"]) * (1 - np.exp(-lam * pl["share"]))
            lst.append(dict(name=pl["name"], p=_r(q)))
        e["scorers_" + side] = sorted(lst, key=lambda x: -x["p"])[:5]
    return e


def update_history(matches, played):
    """Garde le dernier pronostic d'avant-match de chaque rencontre, puis y ajoute le score réel."""
    cols = ["id", "league", "date", "home", "away", "hk", "ak", "p_home", "p_draw", "p_away", "p_over25", "p_btts"]
    h = pd.read_csv(HIST) if HIST.exists() else pd.DataFrame(columns=cols)
    today = str(datetime.now(timezone.utc).date())
    new = pd.DataFrame([dict(id=m["id"], league=m["league"], date=m["date"], home=m["home"], away=m["away"],
                             hk=m["_hk"], ak=m["_ak"], p_home=m["p"]["home"], p_draw=m["p"]["draw"],
                             p_away=m["p"]["away"], p_over25=m["p"]["over_2.5"], p_btts=m["p"]["btts"])
                        for m in matches if m["date"] >= today], columns=cols)
    h = pd.concat([h[~h.id.isin(new.id)], new], ignore_index=True)
    HIST.parent.mkdir(exist_ok=True)
    h.to_csv(HIST, index=False)
    res = played.assign(date=played.date.dt.date.astype(str))[["league", "home", "away", "hg", "ag", "date"]]
    res = res.rename(columns={"home": "hk", "away": "ak", "date": "rdate"})
    j = h.merge(res, on=["league", "hk", "ak"], how="inner")
    j = j[(pd.to_datetime(j.rdate) - pd.to_datetime(j.date)).dt.days.abs() <= 3]
    out = []
    for r in j.sort_values("date", ascending=False).itertuples():
        k = 0 if r.hg > r.ag else (1 if r.hg == r.ag else 2)
        pv = [r.p_home, r.p_draw, r.p_away]
        out.append(dict(league=r.league, date=r.date, home=r.home, away=r.away, score=f"{int(r.hg)}-{int(r.ag)}",
                        p=[_r(x) for x in pv], ok=bool(int(np.argmax(pv)) == k)))
    return out


def export(store, fx, mk, clubs, miss_for, out_dir="site/data"):
    from foot_model import norm_team
    played = clubs.dropna(subset=["hg"]).copy()
    played["season"] = played.date.map(lambda t: t.year if t.month >= 7 else t.year - 1)
    season = season_now(clubs)
    sc = scorers(Path("data") / "fpl")
    mkd = {}
    if mk is not None and len(mk):
        for r in mk.itertuples():
            mkd[(r.league, r.home, r.away)] = r
    disp = {}
    for r in played.sort_values("date").itertuples():
        disp[r.home], disp[r.away] = r.home_raw, r.away_raw
    store = dict(store, _disp=disp)
    matches = []
    for r in fx.sort_values("date").itertuples():
        mdl = store["models"].get(r.league)
        if mdl is None or r.league not in LEAGUES:
            continue
        h, a = norm_team(r.home), norm_team(r.away)
        if h not in mdl._idx or a not in mdl._idx:
            continue
        lg_played = played[played.league == r.league]
        e = match_entry(mdl, h, a, miss_for(store, r.league, h, a), r.league, r, store, lg_played, sc,
                        mkd.get((r.league, h, a)))
        e["_hk"], e["_ak"] = h, a
        matches.append(e)
    recent = update_history(matches, played)
    for m in matches:
        m.pop("_hk"), m.pop("_ak")
    tables = {lg: standings(played[played.league == lg], season) for lg in LEAGUES}
    data = dict(generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), leagues=LEAGUES,
                matches=matches, tables=tables, recent=recent[:150],
                trained_on={k: [int(v[0]), str(v[1])] for k, v in store["trained_on"].items() if k in LEAGUES})
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir, "matches.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"site : {len(matches)} matchs exportés dans {out_dir}/matches.json")
    return data
