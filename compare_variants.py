import sys; 
import pandas as pd
from backtest import *
from foot_model import load_clubs
from epl_enriched import enrich_epl
cl = load_clubs('data'); e = enrich_epl(cl[cl.league=='england'], 'data/fpl')
START, END = '2024-08-01', '2026-11-10'
base = dict(half_life_days=300, ridge=6)
V = {
 'A buts seuls':            dict(**base),
 'B 50% xG':                dict(**base, xg_weight=0.5),
 'C xG seul':               dict(**base, xg_weight=1.0),
 'D buts + absents':        dict(**base, use_absence=True),
 'E 50% xG + absents':      dict(**base, xg_weight=0.5, use_absence=True),
}
res = {}
for k, p in V.items():
    res[k] = rolling(e, START, END, 28, **p)
ref = res['A buts seuls']
rows = [summary(k, v, None if k.startswith('A') else ref) for k, v in res.items()]
print(pd.DataFrame(rows).round(4).to_string(index=False))
# coefficients d'absence appris sur tout l'historique
m = DixonColes(**V['D buts + absents']).fit(e.dropna(subset=['hg']), ref_date=e.dropna(subset=['hg']).date.max())
print('coef absence: b_att=%.3f b_def=%.3f' % (m.b_att, m.b_def))
import pickle; pickle.dump(res, open('variants_result.pkl','wb'))
