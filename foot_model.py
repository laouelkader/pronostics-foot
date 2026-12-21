"""Modèle de probabilités de football : Poisson bivarié type Dixon-Coles,
pondéré par le temps (les matchs récents comptent plus), avec avantage du terrain.

À partir d'une matrice de scores P(buts domicile = i, buts extérieur = j) on dérive
TOUS les marchés basés sur les buts : 1X2, double chance, over/under, BTTS,
score exact, clean sheet, handicaps...
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

MAX_GOALS = 10

# --------------------------------------------------------------------------- #
# Chargement des données
# --------------------------------------------------------------------------- #
_STOP = {"fc", "afc", "cf", "ud", "rcd", "ssc", "sc", "ac", "as", "us", "calcio", "ca", "cd",
         "sv", "vfl", "vfb", "tsg", "fsv", "bsc", "sd", "rc", "ss", "ssd", "1.", "de", "futbol",
         "club", "balompie", "sad", "spa", "fussball", "futebol"}
ALIASES = {  # variantes -> nom canonique (après normalisation)
    "internazionale milano": "inter", "inter milan": "inter",
    "bayern munchen": "bayern munich", "bayern munich": "bayern munich",
    "borussia monchengladbach": "monchengladbach", "gladbach": "monchengladbach",
    "bayer 04 leverkusen": "leverkusen", "bayer leverkusen": "leverkusen",
    "eintracht frankfurt": "frankfurt", "rasenballsport leipzig": "leipzig", "rb leipzig": "leipzig",
    "atletico madrid": "atletico madrid", "athletic club": "athletic bilbao",
    "athletic bilbao": "athletic bilbao",
    "manchester united": "man united", "manchester city": "man city",
    "newcastle united": "newcastle", "tottenham hotspur": "tottenham",
    "wolverhampton wanderers": "wolves", "brighton hove albion": "brighton",
    "west ham united": "west ham", "leeds united": "leeds", "nottingham forest": "nottm forest",
    "leicester city": "leicester", "norwich city": "norwich", "sheffield united": "sheffield utd",
    "west bromwich albion": "west brom", "bournemouth": "bournemouth",
    # doublons constatés entre saisons
    "bor monchengladbach": "monchengladbach", "borussia m gladbach": "monchengladbach",
    "real madrid c f": "real madrid", "lazio roma": "lazio", "acf fiorentina": "fiorentina",
    "atalanta bc": "atalanta", "genoa cfc": "genoa", "uc sampdoria": "sampdoria",
    "celta vigo": "celta", "deportivo alaves": "alaves", "espanyol barcelona": "espanyol",
    "rayo vallecano madrid": "rayo vallecano",
    # noms de la base Fantasy Premier League
    "ipswich": "ipswich town", "luton": "luton town",
    "racing santander": "real racing santander", "deportivo a coruna": "deportivo la coruna",
    "athletic bilbao": "athletic",
    "spurs": "tottenham", "nott m forest": "nottm forest", "man utd": "man united",
}


def norm_team(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'’&]", " ", s)
    s = re.sub(r"\b(1[89]\d\d|20\d\d)\b", " ", s)          # années de fondation
    toks = [t for t in s.split() if t not in _STOP and not re.fullmatch(r"0?\d", t)]
    s = " ".join(toks)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIASES.get(s, s)


_DATE = re.compile(r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\w*\s+([A-Z][a-z]{2})\w*\s+(\d{1,2})(?:\s+(\d{4}))?\s*$")
_TIME = r"(?:\d{1,2}[:.]\d{2}\s+)?"
_NEW = re.compile(rf"^\s*{_TIME}(.+?)\s+v\s+(.+?)(?:\s{{2,}}(\d+)-(\d+)(?:\s*\([^)]*\))?.*)?\s*$")
_OLD = re.compile(rf"^\s*{_TIME}(.+?)\s{{2,}}(\d+)-(\d+)(?:\s*\([^)]*\))?\s+(.+?)\s*(?:\[.*\])?\s*$")
_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def parse_openfootball(path: Path, league: str) -> list[dict]:
    m = re.search(r"_(\d{4})-\d{2}", path.name)
    start_year = int(m.group(1))
    rows, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(("=", "#", "▪")) or not line.strip():
            continue
        d = _DATE.match(line)
        if d:
            mon = _MONTHS[d.group(1)]
            year = int(d.group(3)) if d.group(3) else (start_year if mon >= 7 else start_year + 1)
            cur = pd.Timestamp(year=year, month=mon, day=int(d.group(2)))
            continue
        if cur is None:
            continue
        n = _NEW.match(line)
        if n:
            h, a, hg, ag = n.groups()
        else:
            o = _OLD.match(line)
            if not o:
                continue
            h, hg, ag, a = o.groups()
        awarded = "[awarded" in line
        rows.append(dict(date=cur, league=league, home=norm_team(h), away=norm_team(a),
                         hg=None if hg is None else int(hg), ag=None if ag is None else int(ag),
                         home_raw=h.strip(), away_raw=a.strip(), neutral=False,
                         weight_type=0.0 if awarded else 1.0, awarded=awarded))
    return rows


def load_clubs(data_dir: str | Path = "data") -> pd.DataFrame:
    rows = []
    for p in sorted(Path(data_dir).glob("*_20??-??.txt")):
        rows += parse_openfootball(p, p.name.split("_")[0])
    return pd.DataFrame(rows)


def load_international(data_dir: str | Path = "data", since: str = "2014-01-01") -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "intl.csv", parse_dates=["date"])
    df = df[df.date >= since].copy()
    friendly = df.tournament.str.contains("Friendly", case=False)
    return pd.DataFrame(dict(
        date=df.date, league="international", home=df.home_team.str.lower(), away=df.away_team.str.lower(),
        hg=df.home_score, ag=df.away_score, home_raw=df.home_team, away_raw=df.away_team,
        neutral=df.neutral.astype(str).str.upper().eq("TRUE"),
        weight_type=np.where(friendly, 0.6, 1.0)))


# --------------------------------------------------------------------------- #
# Modèle
# --------------------------------------------------------------------------- #
def _tau(hg, ag, lh, la, rho):
    t = np.ones_like(lh, dtype=float)
    t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
    t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
    t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
    t = np.where((hg == 1) & (ag == 1), 1 - rho, t)
    return t


@dataclass
class DixonColes:
    half_life_days: float = 365.0     # demi-vie du poids temporel
    ridge: float = 2.0                # régularisation (évite les notes extrêmes)
    xg_weight: float = 0.0            # part du xG dans la cible (0 = buts seuls, 1 = xG seul) si dispo
    use_absence: bool = False         # effet des joueurs clés absents (colonnes hm_att, am_att, hm_def, am_def)
    target: tuple = ("hg", "ag")      # colonnes cibles (par ex. cartons : ("hyc", "ayc"))
    use_rho: bool = True              # correction Dixon-Coles des petits scores (buts uniquement)
    teams: list = field(default_factory=list)
    att: np.ndarray | None = None
    dfn: np.ndarray | None = None
    mu: float = 0.0
    home_adv: float = 0.0
    rho: float = 0.0
    b_att: float = 0.0                # un attaquant-clé absent réduit les buts de l'équipe
    b_def: float = 0.0                # un défenseur-clé absent de l'adversaire augmente nos buts
    ref_date: pd.Timestamp | None = None

    def fit(self, df: pd.DataFrame, ref_date=None):
        th, ta = self.target
        df = df.dropna(subset=[th, ta]).copy()
        self.ref_date = pd.Timestamp(ref_date) if ref_date is not None else df.date.max()
        self.teams = sorted(set(df.home) | set(df.away))
        idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        hi = df.home.map(idx).to_numpy()
        ai = df.away.map(idx).to_numpy()
        hg_true = df[th].to_numpy(float)
        ag_true = df[ta].to_numpy(float)
        hg, ag = hg_true.copy(), ag_true.copy()
        if self.xg_weight > 0 and "hxg" in df and th == "hg":
            hx, ax = df.hxg.to_numpy(float), df.axg.to_numpy(float)
            ok = ~np.isnan(hx) & ~np.isnan(ax)
            hg[ok] = (1 - self.xg_weight) * hg[ok] + self.xg_weight * hx[ok]
            ag[ok] = (1 - self.xg_weight) * ag[ok] + self.xg_weight * ax[ok]
        hflag = (~df.neutral.to_numpy(bool)).astype(float)
        age = (self.ref_date - df.date).dt.days.to_numpy(float).clip(min=0)
        w = df.weight_type.to_numpy(float) * (0.5 ** (age / self.half_life_days) if np.isfinite(self.half_life_days) else 1.0)
        z = np.zeros(len(df))
        hma = df.hm_att.to_numpy(float) if self.use_absence else z
        ama = df.am_att.to_numpy(float) if self.use_absence else z
        hmd = df.hm_def.to_numpy(float) if self.use_absence else z
        amd = df.am_def.to_numpy(float) if self.use_absence else z

        def nll(x):
            a, d, mu, h, ba, bd = x[:n], x[n:2 * n], x[2 * n], x[2 * n + 1], x[2 * n + 2], x[2 * n + 3]
            lh = np.exp(mu + h * hflag + a[hi] - d[ai] - ba * hma + bd * amd)
            la = np.exp(mu + a[ai] - d[hi] - ba * ama + bd * hmd)
            f = np.sum(w * (lh - hg * np.log(lh) + la - ag * np.log(la))) + self.ridge * (a @ a + d @ d) + 1e-3 * (ba * ba + bd * bd)
            rh, ra = w * (lh - hg), w * (la - ag)
            ga = np.bincount(hi, rh, n) + np.bincount(ai, ra, n) + 2 * self.ridge * a
            gd = -np.bincount(ai, rh, n) - np.bincount(hi, ra, n) + 2 * self.ridge * d
            gba = -(rh * hma).sum() - (ra * ama).sum() + 2e-3 * ba
            gbd = (rh * amd).sum() + (ra * hmd).sum() + 2e-3 * bd
            return f, np.concatenate([ga, gd, [rh.sum() + ra.sum(), (rh * hflag).sum(), gba, gbd]])

        x0 = np.zeros(2 * n + 4)
        x0[2 * n] = np.log(max(hg.mean(), 0.3))
        res = minimize(nll, x0, jac=True, method="L-BFGS-B", options={"maxiter": 600})
        x = res.x
        self.att, self.dfn, self.mu, self.home_adv = x[:n], x[n:2 * n], x[2 * n], x[2 * n + 1]
        self.b_att, self.b_def = (x[2 * n + 2], x[2 * n + 3]) if self.use_absence else (0.0, 0.0)

        if self.use_rho:
            lh = np.exp(self.mu + self.home_adv * hflag + self.att[hi] - self.dfn[ai] - self.b_att * hma + self.b_def * amd)
            la = np.exp(self.mu + self.att[ai] - self.dfn[hi] - self.b_att * ama + self.b_def * hmd)

            def neg(rho):
                t = _tau(hg_true, ag_true, lh, la, rho)
                return -np.sum(w * np.log(np.clip(t, 1e-9, None)))
            self.rho = minimize_scalar(neg, bounds=(-0.3, 0.3), method="bounded").x
        self._idx = idx
        return self

    # -- prédiction ---------------------------------------------------------
    def expected_goals(self, home: str, away: str, neutral=False, miss=(0.0, 0.0, 0.0, 0.0)):
        """miss = (att_miss domicile, def_miss domicile, att_miss extérieur, def_miss extérieur)"""
        i, j = self._idx[home], self._idx[away]
        hma, hmd, ama, amd = miss
        lh = np.exp(self.mu + (0 if neutral else self.home_adv) + self.att[i] - self.dfn[j] - self.b_att * hma + self.b_def * amd)
        la = np.exp(self.mu + self.att[j] - self.dfn[i] - self.b_att * ama + self.b_def * hmd)
        return float(lh), float(la)

    def score_matrix(self, home: str, away: str, neutral=False, miss=(0.0, 0.0, 0.0, 0.0)) -> np.ndarray:
        lh, la = self.expected_goals(home, away, neutral, miss)
        g = np.arange(MAX_GOALS + 1)
        P = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        P[0, 0] *= 1 - lh * la * self.rho
        P[0, 1] *= 1 + lh * self.rho
        P[1, 0] *= 1 + la * self.rho
        P[1, 1] *= 1 - self.rho
        return P / P.sum()

    def predict(self, home: str, away: str, neutral=False, miss=(0.0, 0.0, 0.0, 0.0)) -> dict:
        return markets(self.score_matrix(home, away, neutral, miss), *self.expected_goals(home, away, neutral, miss))

    def rankings(self) -> pd.DataFrame:
        r = pd.DataFrame(dict(team=self.teams, attack=self.att, defence=self.dfn))
        r["strength"] = r.attack + r.defence
        return r.sort_values("strength", ascending=False).reset_index(drop=True)


def markets(P: np.ndarray, xg_home: float, xg_away: float) -> dict:
    g = np.arange(P.shape[0])
    H, A = np.meshgrid(g, g, indexing="ij")
    total = H + A
    out = dict(xg_home=xg_home, xg_away=xg_away,
               p_home=P[H > A].sum(), p_draw=P[H == A].sum(), p_away=P[H < A].sum())
    out["p_1x"] = out["p_home"] + out["p_draw"]
    out["p_x2"] = out["p_draw"] + out["p_away"]
    out["p_12"] = out["p_home"] + out["p_away"]
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        out[f"p_over_{line}"] = P[total > line].sum()
    out["p_btts"] = P[(H > 0) & (A > 0)].sum()
    out["p_home_clean_sheet"] = P[A == 0].sum()
    out["p_away_clean_sheet"] = P[H == 0].sum()
    for line in (0.5, 1.5, 2.5):
        out[f"p_home_over_{line}"] = P[H > line].sum()
        out[f"p_away_over_{line}"] = P[A > line].sum()
    out["p_home_win_by_2+"] = P[(H - A) >= 2].sum()
    out["p_away_win_by_2+"] = P[(A - H) >= 2].sum()
    flat = sorted(((P[i, j], f"{i}-{j}") for i in g for j in g), reverse=True)[:5]
    out["top_scores"] = [(s, float(p)) for p, s in flat]
    return {k: (float(v) if not isinstance(v, list) else v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Évaluation (backtest temporel : on n'utilise jamais le futur)
# --------------------------------------------------------------------------- #
def evaluate(df: pd.DataFrame, train_end: str, test_end: str | None = None, **params) -> dict:
    df = df.dropna(subset=["hg", "ag"])
    train = df[df.date < train_end]
    test = df[df.date >= train_end]
    if test_end:
        test = test[test.date < test_end]
    m = DixonColes(**params).fit(train, ref_date=pd.Timestamp(train_end))
    test = test[test.home.isin(m._idx) & test.away.isin(m._idx)]
    # baseline : fréquences globales d'entraînement
    tr_res = np.sign(train.hg - train.ag)
    base = np.array([(tr_res == 1).mean(), (tr_res == 0).mean(), (tr_res == -1).mean()])
    base_o25 = ((train.hg + train.ag) > 2.5).mean()
    base_btts = ((train.hg > 0) & (train.ag > 0)).mean()

    ll = ll_b = brier = brier_b = 0.0
    ll_o, ll_ob, ll_g, ll_gb = [], [], [], []
    hits = 0
    probs, outcomes = [], []
    for r in test.itertuples():
        p = m.predict(r.home, r.away, r.neutral)
        pv = np.array([p["p_home"], p["p_draw"], p["p_away"]])
        k = 0 if r.hg > r.ag else (1 if r.hg == r.ag else 2)
        y = np.eye(3)[k]
        ll -= np.log(pv[k]); ll_b -= np.log(base[k])
        brier += ((pv - y) ** 2).sum(); brier_b += ((base - y) ** 2).sum()
        hits += int(pv.argmax() == k)
        o = float(r.hg + r.ag > 2.5); b = float(r.hg > 0 and r.ag > 0)
        ll_o.append(-(o * np.log(p["p_over_2.5"]) + (1 - o) * np.log(1 - p["p_over_2.5"])))
        ll_ob.append(-(o * np.log(base_o25) + (1 - o) * np.log(1 - base_o25)))
        ll_g.append(-(b * np.log(p["p_btts"]) + (1 - b) * np.log(1 - p["p_btts"])))
        ll_gb.append(-(b * np.log(base_btts) + (1 - b) * np.log(1 - base_btts)))
        probs.append(pv); outcomes.append(k)
    n = len(test)
    return dict(n=n, logloss_1x2=ll / n, logloss_1x2_baseline=ll_b / n,
                brier_1x2=brier / n, brier_1x2_baseline=brier_b / n, accuracy_1x2=hits / n,
                logloss_over25=np.mean(ll_o), logloss_over25_baseline=np.mean(ll_ob),
                logloss_btts=np.mean(ll_g), logloss_btts_baseline=np.mean(ll_gb),
                rho=m.rho, home_adv=m.home_adv, probs=np.array(probs), outcomes=np.array(outcomes))
