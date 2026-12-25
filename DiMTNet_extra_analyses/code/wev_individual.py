# Do voters who use the internet or Facebook dislike other parties more?
# Main model: age, age squared, gender, education, political interest, within each survey.
import re
import numpy as np, pandas as pd
from scipy.stats import t as T
K = range(1, 24)
P, S, L = [f'PARTY_{i}' for i in K], [f'SHARE_{i}' for i in K], [f'LEADER_{i}' for i in K]
USE = ['INTERNET', 'FACEBOOK_USE', 'FACEBOOK_POL']
CAT = ['GENDER', 'EDUCATION', 'INTEREST', 'PID_STR']
KEY = ['COUNTRY', 'YEAR', 'STUDYID']

def spread(x, w):
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    w = np.where(ok, w, 0.0); x = np.where(ok, x, 0.0)
    with np.errstate(all='ignore'):
        w = w / w.sum(1, keepdims=True)
        s = np.sqrt((w * (x - (w * x).sum(1, keepdims=True)) ** 2).sum(1))
    s[ok.sum(1) < 2] = np.nan
    return s

out = []
for c in pd.read_csv('WEV.csv', usecols=KEY + P + S + L + USE + CAT + ['AGE', 'LR_SELF'], dtype=str, encoding='latin1', chunksize=30000):
    c = c[c.YEAR.astype(float) >= 2000]
    if len(c) == 0: continue
    n = lambda q: c[q].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    d = c[KEY + USE + CAT].copy()
    x, w, z = n(P), n(S), n(L)
    d['party'], d['leader'] = spread(x, w), spread(z, w)
    d['age'] = pd.to_numeric(c.AGE, errors='coerce') / 10
    lr = pd.to_numeric(c.LR_SELF.replace({'Left': '0', 'Right': '10'}), errors='coerce')
    d['lr'] = lr.where((lr >= 0) & (lr <= 10)); d['extreme'] = (d.lr - 5).abs()
    out.append(d)
d = pd.concat(out).reset_index(drop=True)
for c in ['YEAR', 'STUDYID']: d[c] = d[c].astype(float).astype(int)
for u in USE: d[u] = d[u].map({'Yes': 1.0, 'No': 0.0})
for c in CAT: d[c] = d[c].where(~d[c].fillna('.').str.match(r'^\.[a-z]?$'), 'missing')

def gap(g, y, u, cats):
    g = g[[y, u, 'age'] + CAT].dropna()
    if len(g) < 200 or g[u].sum() < 50 or (1 - g[u]).sum() < 50: return None
    X = [np.ones(len(g)), g[u].values]
    if cats is not None:
        X += [g.age.values, g.age.values ** 2]
        for c in cats: X += list(pd.get_dummies(g[c], drop_first=True, dtype=float).values.T)
    X = np.column_stack(X); Y = g[y].values
    B = np.linalg.pinv(X.T @ X); b = B @ X.T @ Y; e = Y - X @ b
    V = B @ ((X * (e ** 2)[:, None]).T @ X) @ B * len(Y) / (len(Y) - X.shape[1])
    return b[1], V[1, 1], len(Y), Y.std()

def pool(r):
    b, v = r.b.values, r.v.values; w = 1 / v
    q = (w * (b - (w * b).sum() / w.sum()) ** 2).sum()
    tau = max(0, (q - len(b) + 1) / (w.sum() - (w ** 2).sum() / w.sum())) if len(b) > 1 else 0
    w = 1 / (v + tau); m = (w * b).sum() / w.sum()
    s = pd.Series(w * (b - m)).groupby(r.country.values).sum(); G = len(s)
    se = np.sqrt((s ** 2).sum() * G / (G - 1)) / w.sum(); t = T.ppf(.975, G - 1)
    return m, m - t * se, m + t * se, 2 * T.sf(abs(m / se), G - 1), G, np.sqrt(tau)

SPEC = {'no controls': None, 'MAIN': ['GENDER', 'EDUCATION', 'INTEREST'], 'MAIN + party closeness': CAT}
rows, summ = [], []
for y in ['party', 'leader', 'extreme']:
    for u in USE:
        for name, cats in SPEC.items():
            r = []
            for (c, yr, st), g in d.groupby(KEY):
                f = gap(g, y, u, cats)
                if f: r.append([y, u, name, c, yr, st, *f])
            r = pd.DataFrame(r, columns=['outcome', 'use', 'model', 'country', 'year', 'studyid', 'b', 'v', 'n', 'sd'])
            if r.country.nunique() < 3: continue
            rows.append(r); m, lo, hi, p, G, tau = pool(r); sd = np.average(r.sd, weights=r.n)
            summ.append([y, u, name, len(r), G, r.n.sum(), m, lo, hi, p, m / sd, tau, (r.b > 0).mean()])
s = pd.DataFrame(summ, columns=['outcome', 'use', 'model', 'surveys', 'countries', 'voters', 'gap', 'low', 'high', 'p', 'gap_in_sd', 'tau', 'share_positive'])
pd.concat(rows).to_csv('wev_individual_by_survey.csv', index=False)
s.to_csv('wev_individual_results.csv', index=False)
g = d.groupby(KEY)
e = g[['party', 'leader', 'INTERNET', 'FACEBOOK_USE', 'FACEBOOK_POL', 'extreme']].mean().join(g.lr.std().rename('lr_sd')).join(g.size().rename('voters')).reset_index()
e.to_csv('wev_election_extra.csv', index=False)
old = pd.read_csv('wev_election_polarisation.csv').merge(e, left_on='studyid', right_on='STUDYID')
print('check against saved scores, largest difference:', (old.party_weighted - old.party).abs().max())
print('\nGAP: users minus non-users, on the 0-10 rating scale'); print(s.round(4).to_string(index=False))
print('\nBY ELECTION'); print(e.drop(columns='extreme').round(4).to_csv(index=False))
print('CODEBOOK'); t = open('Codebook.txt').read().split('\n')
hit = sorted({j for i, a in enumerate(t) if re.search(r'INTERNET|FACEBOOK|NEWSPAPERS|LR_SELF|INTEREST', a) for j in range(i, min(i + 6, len(t)))})
print('\n'.join(t[j] for j in hit)[:6000])
