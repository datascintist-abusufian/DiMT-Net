# Do voters who follow campaigns online hold more polarised party ratings once survey weights are applied?
# American National Election Studies: 1996, 1998, 2000, 2004, 2016, 2020, 2024. Run from the second-data folder.
# Fixed before the results were seen: outcomes, controls, elections and equal weight for each election.
import glob, io, zipfile, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
LOG = open('analysis12_weighted_voters.txt', 'w')
def say(x=''):
    print(x, flush=True); LOG.write(str(x) + '\n')
def read(key, cols):
    f = [f for f in glob.glob('**/*', recursive=True) if 'timeseries_' + key in f.lower() and f.lower().endswith(('.zip', '.csv', '.dta'))][0]; name, raw = f, None
    if f.lower().endswith('.zip'):
        z = zipfile.ZipFile(f); i = max((i for i in z.infolist() if i.filename.lower().endswith(('.csv', '.dta')) and '__MACOSX' not in i.filename), key=lambda i: i.file_size); name, raw = i.filename, z.read(i)
    src = io.BytesIO(raw) if raw is not None else f
    d = pd.read_csv(src, usecols=cols, encoding='latin-1', low_memory=False) if name.lower().endswith('.csv') else pd.read_stata(src, columns=cols, convert_categoricals=False)
    return d.apply(pd.to_numeric, errors='coerce')
YEARS = [1996, 1998, 2000, 2004, 2016, 2020, 2024]; OUT = {'party': 'Spread of party ratings', 'leader': 'Spread of candidate ratings', 'extreme': 'Left-right extremity'}
c = read('cdf', ['VCF0004', 'VCF0006', 'VCF0006a', 'VCF0009z', 'VCF0101', 'VCF0104', 'VCF0110', 'VCF0310', 'VCF0305', 'VCF0218', 'VCF0224', 'VCF0424', 'VCF0426', 'VCF0803', 'VCF0745'])
c = c[c.VCF0004.isin(YEARS)].rename(columns={'VCF0004': 'year', 'VCF0006': 'id', 'VCF0006a': 'person', 'VCF0009z': 'w'})
parts = []
for y, idc, net, fb, post, psu, st in ((2016, 'V160001', 'V161363d', None, None, 'V160202', 'V160201'), (2020, 'V200001', 'V201629c', 'V202541a', 'V200010b', 'V200010c', 'V200010d'), (2024, 'V240001', 'V241600c', 'V242577a', 'V240107b', 'V240107c', 'V240107d')):
    d = read(str(y), [v for v in (idc, net, fb, post, psu, st) if v]).rename(columns={idc: 'id', net: 'net', psu: 'psu', st: 'stratum'})
    if fb: d = d.rename(columns={fb: 'fb', post: 'wpost'})
    d['year'] = y; n = d.id.isin(c[c.year == y].id).sum(); say(f'{y}: {n} of {len(d)} interviews matched to the cumulative file'); parts.append(d)
c = c.merge(pd.concat(parts), on=['year', 'id'], how='left')
one = lambda s, no: s.map({1: 1., no: 0.})
c['user'] = np.where(c.year <= 2004, one(c.VCF0745, 5), one(c.net, 0)); c['facebook'] = one(c.fb, 0)
T = lambda v: c[v].where(c[v].between(0, 97)) / 10                 # 0-10 scale, as in the European surveys
c['party'] = (T('VCF0218') - T('VCF0224')).abs() / 2; c['leader'] = (T('VCF0424') - T('VCF0426')).abs() / 2   # Wagner spread for two parties
c['extreme'] = (c.VCF0803.where(c.VCF0803.between(1, 7)) - 4).abs() * 10 / 6
c['age'] = c.VCF0101.where(c.VCF0101.between(17, 99)) / 10; c['age2'] = c.age ** 2
for v, k, lo, hi in (('VCF0104', 'sex', 1, 3), ('VCF0110', 'edu', 1, 4), ('VCF0310', 'int', 1, 3), ('VCF0305', 'pid', 1, 4)): c[k] = c[v].where(c[v].between(lo, hi))
MAIN = ['sex', 'edu', 'int']; MORE = MAIN + ['pid']
def design(d, use, cats):
    X = [np.ones(len(d)), d[use].values, d.age.values, d.age2.values]
    for k in cats: X += [(d[k].values == v).astype(float) for v in sorted(d[k].unique())[1:]]
    return np.column_stack(X)
def prep(y, use, out, cats, wt='w'):
    d = c[c.year == y].dropna(subset=[use, out, 'age', wt] + cats); d = d[d[wt] > 0]; X = design(d, use, cats)
    return dict(year=y, X=X, y=d[out].values, w=(d[wt] / d[wt].mean()).values, p=d.person.values, u=d[use].values, g=(d.stratum * 1000 + d.psu).values)
def fit(q, w):
    A = (q['X'] * w[:, None]).T; return np.linalg.lstsq(A @ q['X'], A @ q['y'], rcond=1e-10)[0]
def se(q, w):          # robust; clustered by sampling unit in 2016-2024
    b = fit(q, w); e = q['X'] * (w * (q['y'] - q['X'] @ b))[:, None]; H = np.linalg.pinv((q['X'] * w[:, None]).T @ q['X'])
    if np.isfinite(q['g']).all():
        k = pd.factorize(q['g'])[0]; S = np.zeros((k.max() + 1, e.shape[1])); np.add.at(S, k, e); G = len(S); M = S.T @ S * G / (G - 1)
    else: M = e.T @ e * len(e) / (len(e) - e.shape[1])
    return b[1], np.sqrt((H @ M @ H)[1, 1])
def overall(Q, B=2000):  # every election counts equally; resample people, who can appear in more than one study
    ids = np.unique(np.concatenate([q['p'] for q in Q])); ix = [np.searchsorted(ids, q['p']) for q in Q]; rng = np.random.default_rng(42)
    est = lambda m: np.array([np.mean([fit(q, (q['w'] if wt else 1.) * m[i])[1] for q, i in zip(Q, ix)]) for wt in (False, True)])
    pt = est(np.ones(len(ids))); bs = np.array([est(np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)) for _ in range(B)])
    pt, bs = np.append(pt, pt[1] - pt[0]), np.c_[bs, bs[:, 1] - bs[:, 0]]; s = bs.std(0, ddof=1)
    return pt, np.quantile(bs, [.025, .975], axis=0), 2 * (1 - norm(np.abs(pt / s)))
from math import erf
norm = np.vectorize(lambda z: (1 + erf(z / 2 ** .5)) / 2)
say('\nShare who saw or heard campaign information online'); 
for y in YEARS:
    d = c[(c.year == y) & c.user.notna() & (c.w > 0)]; say(f'  {y}: n={len(d)}, unweighted {d.user.mean():.1%}, weighted {np.average(d.user, weights=d.w):.1%}')
rows, el = [], []
def block(title, use, years, cats, outs, wt='w'):
    say('\n' + title); say(f"  {'outcome':<29}{'interviews':>10}{'unweighted':>26}{'weighted':>26}{'weighted minus unweighted':>32}   p weighted")
    for o in outs:
        Q = [prep(y, use, o, cats, wt) for y in years if prep(y, use, o, cats, wt)['u'].sum() >= 50]; pt, ci, p = overall(Q); n = sum(len(q['y']) for q in Q)
        sd = np.sqrt(np.mean([np.average((q['y'] - np.average(q['y'], weights=q['w'])) ** 2, weights=q['w']) for q in Q])); r = dict(test=title, outcome=OUT[o], elections=len(Q), interviews=n, people=len(np.unique(np.concatenate([q['p'] for q in Q]))), sd=sd)
        for j, k in enumerate(('unweighted', 'weighted', 'difference')): r.update({k: pt[j], k + '_low': ci[0, j], k + '_high': ci[1, j], k + '_p': p[j]})
        rows.append(r); f = lambda j: f'{pt[j]:+.3f} [{ci[0, j]:+.3f}, {ci[1, j]:+.3f}]'; say(f'  {OUT[o]:<29}{n:>10}{f(0):>26}{f(1):>26}{f(2):>32}   {p[1]:.4f}   ({pt[1] / sd:+.2f} SD, {len(Q)} elections)')
        for q in Q:
            r = dict(test=title, outcome=OUT[o], year=q['year'], interviews=len(q['y']), users=int(q['u'].sum()))
            for k, w in (('unweighted', np.ones(len(q['y']))), ('weighted', q['w'])): r[k], r[k + '_se'] = se(q, w)
            el.append(r)
block('MAIN: campaign information online, adjusted for age, gender, education and interest', 'user', YEARS, MAIN, list(OUT))
block('NO CONTROLS', 'user', YEARS, [], list(OUT))
block('MAIN plus strength of partisanship', 'user', YEARS, MORE, list(OUT))
block('MAIN, 1996-2004', 'user', [1996, 1998, 2000, 2004], MAIN, list(OUT))
block('MAIN, 2016-2024', 'user', [2016, 2020, 2024], MAIN, list(OUT))
block('FACEBOOK, any use, 2020 and 2024, post-election weights', 'facebook', [2020, 2024], MAIN, list(OUT), 'wpost')
E = pd.DataFrame(el); R = pd.DataFrame(rows); m = R[R.test.str.startswith('MAIN: ')]; p = m.weighted_p.values; o = np.argsort(p); h = np.empty(3); h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (3 - np.arange(3))))
say('\nHolm-adjusted p for the three weighted main tests: ' + ', '.join(f'{a} {b:.4f}' for a, b in zip(m.outcome, h)))
say('\nMAIN test by election (difference in points on a 0-10 scale, standard error)'); say(E[E.test.str.startswith('MAIN: ')].drop(columns='test').round(3).to_string(index=False))
R.to_csv('anes_weighted_overall.csv', index=False); E.to_csv('anes_weighted_by_election.csv', index=False); say('FINISHED'); LOG.close()
