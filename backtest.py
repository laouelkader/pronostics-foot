"""Backtest glissant : on réentraîne tous les `step` jours avec le seul passé, puis on prédit la période suivante.
Sert à comparer des variantes du modèle sur EXACTEMENT les mêmes matchs.
"""
import numpy as np
import pandas as pd

from foot_model import DixonColes


def rolling(df, start, end, step_days=28, **params):
    df = df.dropna(subset=["hg", "ag"]).sort_values("date")
    out = []
    t = pd.Timestamp(start)
    while t < pd.Timestamp(end):
        t2 = t + pd.Timedelta(days=step_days)
        train, test = df[df.date < t], df[(df.date >= t) & (df.date < t2)]
        if len(test):
            m = DixonColes(**params).fit(train, ref_date=t)
            for r in test.itertuples():
                if r.home not in m._idx or r.away not in m._idx:
                    continue
                miss = (r.hm_att, r.hm_def, r.am_att, r.am_def) if params.get("use_absence") else (0, 0, 0, 0)
                p = m.predict(r.home, r.away, bool(r.neutral), miss)
                out.append(dict(date=r.date, home=r.home, away=r.away, hg=r.hg, ag=r.ag,
                                p1=p["p_home"], px=p["p_draw"], p2=p["p_away"], o25=p["p_over_2.5"],
                                btts=p["p_btts"], xgh=p["xg_home"], xga=p["xg_away"]))
        t = t2
    return pd.DataFrame(out)


def scores(pr, base=None):
    """Métriques par match (tableaux) pour calculer moyennes et écarts-types."""
    k = np.where(pr.hg > pr.ag, 0, np.where(pr.hg == pr.ag, 1, 2))
    P = pr[["p1", "px", "p2"]].to_numpy()
    ll = -np.log(P[np.arange(len(pr)), k])
    br = ((P - np.eye(3)[k]) ** 2).sum(1)
    o = ((pr.hg + pr.ag) > 2.5).astype(float).to_numpy()
    b = ((pr.hg > 0) & (pr.ag > 0)).astype(float).to_numpy()
    ll_o = -(o * np.log(pr.o25) + (1 - o) * np.log(1 - pr.o25))
    ll_b = -(b * np.log(pr.btts) + (1 - b) * np.log(1 - pr.btts))
    # RPS (ranked probability score) : standard en prévision de football
    cp, co = np.cumsum(P, 1)[:, :2], np.cumsum(np.eye(3)[k], 1)[:, :2]
    rps = ((cp - co) ** 2).sum(1) / 2
    return dict(ll=ll, brier=br, ll_over25=ll_o.to_numpy(), ll_btts=ll_b.to_numpy(), rps=rps,
                acc=(P.argmax(1) == k).astype(float))


def summary(name, pr, ref=None):
    s = scores(pr)
    row = dict(variante=name, n=len(pr), logloss=s["ll"].mean(), rps=s["rps"].mean(), brier=s["brier"].mean(),
               acc=s["acc"].mean(), over25=s["ll_over25"].mean(), btts=s["ll_btts"].mean())
    if ref is not None:
        d = s["ll"] - scores(ref)["ll"]
        row["Δlogloss vs réf (±err)"] = f"{d.mean():+.4f} ±{d.std() / np.sqrt(len(d)):.4f}"
    return row
