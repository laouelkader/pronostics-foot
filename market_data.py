"""Données football-data.co.uk : tirs, tirs cadrés, corners et cotes des bookmakers (5 grands championnats).

- download(data_dir)        télécharge data/fd/<ligue>_<saison>.csv (2019/20 -> saison en cours) + fixtures.csv
- attach(clubs, data_dir)   ajoute tirs / cotes à la table des matchs, après recoupement des noms et des scores

Les noms d'équipes de football-data.co.uk (« Nott'm Forest », « Ath Madrid », « M'gladbach »...) sont reliés
automatiquement à ceux de la base : on cherche, pour chaque nom, l'équipe de la base qui a joué le même jour
(±1 jour) avec le même score. Aucun dictionnaire à tenir à jour.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CODES = {"england": "E0", "deutschland": "D1", "espana": "SP1", "italy": "I1", "france": "F1"}
SEASONS = list(range(2019, 2027))
BASE = "https://football-data.co.uk"
# cotes 1X2, par ordre de préférence : Pinnacle clôture, moyenne clôture, Pinnacle, moyenne, Bet365
ODDS_SETS = [("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA"), ("PSH", "PSD", "PSA"),
             ("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A")]
MAX_SETS = [("MaxCH", "MaxCD", "MaxCA"), ("MaxH", "MaxD", "MaxA")]
OU_SETS = [("PC>2.5", "PC<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("P>2.5", "P<2.5"), ("Avg>2.5", "Avg<2.5")]


def _get(url, dest):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "foot-model/1.0"})
        with urllib.request.urlopen(req, timeout=40) as r:
            b = r.read()
        if len(b) < 200:
            return False
        dest.write_bytes(b)
        return True
    except Exception as e:  # saison pas encore publiée, site indisponible...
        print("  échec", url, type(e).__name__)
        return False


def download(data_dir="data", seasons=SEASONS):
    d = Path(data_dir) / "fd"
    d.mkdir(parents=True, exist_ok=True)
    cur = max(seasons)
    n = 0
    for lg, code in CODES.items():
        for y in seasons:
            dest = d / f"{lg}_{y}.csv"
            if dest.exists() and y < cur:      # saisons terminées : déjà téléchargées, on ne refait pas l'appel
                continue
            n += _get(f"{BASE}/mmz4281/{str(y)[2:]}{str(y + 1)[2:]}/{code}.csv", dest)
    _get(f"{BASE}/fixtures.csv", d / "fixtures.csv")    # matchs à venir avec cotes actuelles
    print(f"football-data.co.uk : {n} fichiers mis à jour dans {d}")


def _read(p):
    df = pd.read_csv(p, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    df.columns = df.columns.str.replace("^(\ufeff|ï»¿)", "", regex=True).str.strip()   # BOM éventuel
    df = df.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
    df["date"] = pd.to_datetime(df.Date, dayfirst=True, format="mixed", errors="coerce")
    return df


def _pick(df, sets):
    """Première série de colonnes disponible, ligne par ligne."""
    out = np.full((len(df), len(sets[0])), np.nan)
    for cols in sets:
        if all(c in df for c in cols):
            v = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            fill = np.isnan(out).any(1) & ~np.isnan(v).any(1)
            out[fill] = v[fill]
    return out


def load_fd(data_dir="data"):
    frames = []
    for p in sorted((Path(data_dir) / "fd").glob("*_20??.csv")):
        lg = p.stem.rsplit("_", 1)[0]
        df = _read(p)
        df["league"] = lg
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return _standard(pd.concat(frames, ignore_index=True))


def _standard(df):
    o = _pick(df, ODDS_SETS)
    mx = _pick(df, MAX_SETS)
    ou = _pick(df, OU_SETS)
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    return pd.DataFrame(dict(
        date=df.date, league=df.league, fd_home=df.HomeTeam.str.strip(), fd_away=df.AwayTeam.str.strip(),
        fhg=num("FTHG"), fag=num("FTAG"), hs=num("HS"), as_=num("AS"), hst=num("HST"), ast=num("AST"),
        hc=num("HC"), ac=num("AC"), fxg_h=num("HxG"), fxg_a=num("AxG"), odd_h=o[:, 0], odd_d=o[:, 1], odd_a=o[:, 2],
        max_h=mx[:, 0], max_d=mx[:, 1], max_a=mx[:, 2], odd_o25=ou[:, 0], odd_u25=ou[:, 1])).reset_index(drop=True)


def name_map(fd, clubs):
    """nom football-data -> nom de la base, appris sur les matchs communs (même ligue, ±1 jour, même score)."""
    base = clubs.dropna(subset=["hg"])[["league", "date", "home", "away", "hg", "ag"]]
    f = fd.dropna(subset=["fhg", "date"])
    votes = []
    for lag in (-1, 0, 1):
        b = base.assign(date=base.date + pd.Timedelta(days=lag))
        m = f.merge(b, left_on=["league", "date", "fhg", "fag"], right_on=["league", "date", "hg", "ag"])
        votes += [m[["league", "fd_home", "home"]].set_axis(["league", "fd", "base"], axis=1),
                  m[["league", "fd_away", "away"]].set_axis(["league", "fd", "base"], axis=1)]
    v = pd.concat(votes).value_counts().rename("n").reset_index()
    tot = v.groupby(["league", "fd"]).n.transform("sum")
    v["share"] = v.n / tot
    best = v.sort_values("n", ascending=False).drop_duplicates(["league", "fd"])
    best = best[(best.n >= 3) & (best.share >= 0.5)]
    return {(r.league, r.fd): r.base for r in best.itertuples()}


def attach(clubs, data_dir="data", rep=None):
    """Ajoute tirs, tirs cadrés, corners et cotes à `clubs`. Les scores sont recoupés (4e source)."""
    rep = {} if rep is None else rep
    fd = load_fd(data_dir)
    if fd.empty:
        return clubs
    mp = name_map(fd, clubs)
    fd["home"] = [mp.get((l, t)) for l, t in zip(fd.league, fd.fd_home)]
    fd["away"] = [mp.get((l, t)) for l, t in zip(fd.league, fd.fd_away)]
    unmapped = sorted({(l, t) for l, t, h in zip(fd.league, fd.fd_home, fd.home) if h is None})
    fd = fd.dropna(subset=["home", "away", "date"])
    fd["season"] = fd.date.map(lambda t: t.year if t.month >= 7 else t.year - 1)
    key = ["league", "season", "home", "away"]
    fd = fd.drop_duplicates(key, keep="last")
    cols = ["fhg", "fag", "hs", "as_", "hst", "ast", "hc", "ac", "fxg_h", "fxg_a", "odd_h", "odd_d", "odd_a",
            "max_h", "max_d", "max_a", "odd_o25", "odd_u25"]
    clubs = clubs.drop(columns=[c for c in cols if c in clubs]).merge(fd[key + cols], on=key, how="left")
    both = clubs.dropna(subset=["hg", "fhg"])
    bad = both[(both.hg != both.fhg) | (both.ag != both.fag)]
    rep["recoupement_footballdata_vs_base"] = dict(communs=len(both), identiques=len(both) - len(bad),
                                                   divergents=bad[key + ["hg", "ag", "fhg", "fag"]],
                                                   noms_non_relies=len(unmapped))
    if len(bad):   # désaccord : match exclu de l'entraînement, comme pour les autres sources
        clubs.loc[bad.index, "weight_type"] = 0.0
    # tirs inutilisables si le score diffère
    clubs.loc[bad.index, ["hs", "as_", "hst", "ast", "fxg_h", "fxg_a"]] = np.nan
    rep["matchs_avec_tirs"] = int(clubs.hst.notna().sum())
    rep["matchs_avec_cotes"] = int(clubs.odd_h.notna().sum())
    return clubs.drop(columns=["fhg", "fag"])


def upcoming_market(clubs, data_dir="data"):
    """Cotes actuelles des matchs à venir (fixtures.csv) -> probabilités du marché, noms de la base."""
    p = Path(data_dir) / "fd" / "fixtures.csv"
    hist = load_fd(data_dir)
    if not p.exists() or hist.empty:
        return pd.DataFrame()
    fx = _read(p)
    inv = {v: k for k, v in CODES.items()}
    fx["league"] = fx.Div.map(inv)
    fx = _standard(fx.dropna(subset=["league"]))
    mp = name_map(hist, clubs)
    fx["home"] = [mp.get((l, t)) for l, t in zip(fx.league, fx.fd_home)]
    fx["away"] = [mp.get((l, t)) for l, t in zip(fx.league, fx.fd_away)]
    fx = fx.dropna(subset=["home", "away"])
    m = market_probs(fx[["odd_h", "odd_d", "odd_a"]].to_numpy())
    fx["m_home"], fx["m_draw"], fx["m_away"] = m[:, 0], m[:, 1], m[:, 2]
    return fx[["league", "home", "away", "m_home", "m_draw", "m_away", "max_h", "max_d", "max_a"]]


# --------------------------------------------------------------------------- #
# xG approché par les tirs (toutes ligues)
# --------------------------------------------------------------------------- #
def fit_shot_xg(df):
    """Buts ≈ a·tirs cadrés + b·tirs non cadrés (moindres carrés positifs, sur les matchs passés fournis)."""
    d = df.dropna(subset=["hst", "ast", "hs", "as_", "hg"])
    if len(d) < 200:
        return (0.30, 0.02)
    X = np.r_[np.c_[d.hst, (d.hs - d.hst).clip(lower=0)], np.c_[d.ast, (d.as_ - d.ast).clip(lower=0)]]
    y = np.r_[d.hg, d.ag]
    from scipy.optimize import nnls
    return tuple(nnls(X, y)[0])


def add_shot_xg(df, coefs):
    """Remplit hxg/axg avec l'approximation par les tirs là où il n'y a pas de vrai xG."""
    a, b = coefs
    df = df.copy()
    sx_h = a * df.hst + b * (df.hs - df.hst).clip(lower=0)
    sx_a = a * df.ast + b * (df.as_ - df.ast).clip(lower=0)
    if "fxg_h" in df:                       # vrai xG football-data (depuis 2026/27) prioritaire sur l'approximation
        sx_h, sx_a = df.fxg_h.fillna(sx_h), df.fxg_a.fillna(sx_a)
    for c, s in (("hxg", sx_h), ("axg", sx_a)):
        df[c] = df[c].fillna(s) if c in df else s
    return df


# --------------------------------------------------------------------------- #
# Probabilités du marché
# --------------------------------------------------------------------------- #
def market_probs(odds):
    """Cotes -> probabilités sans marge (méthode puissance : la marge pèse plus sur les outsiders)."""
    from scipy.optimize import brentq
    o = np.asarray(odds, float)
    out = np.full(o.shape, np.nan)
    for i, row in enumerate(o):
        if np.isnan(row).any() or (row <= 1).any():
            continue
        inv = 1 / row
        try:
            k = brentq(lambda k: (inv ** k).sum() - 1, 0.5, 3.0)
        except ValueError:
            k = 1.0
        p = inv ** k
        out[i] = p / p.sum()
    return out


if __name__ == "__main__":
    download(sys.argv[1] if len(sys.argv) > 1 else "data")
