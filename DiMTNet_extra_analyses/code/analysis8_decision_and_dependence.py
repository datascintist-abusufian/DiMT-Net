# Watchlist, probability forecasts, Diebold-Mariano tests, dependence between countries, descriptives.
# Needs vdem.pkl (extract_vdem.py) and a3.pkl (analysis3_separate_inputs.py).
import io, contextlib, pickle, warnings
warnings.filterwarnings('ignore')
a1 = open('analysis1_rater_and_uncertainty.py').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(a1[:a1.index("print('MAIN (paper")])
LOG = open('../results/my_rerun/analysis8_decision_and_dependence.txt', 'w')

def say(x=''):
    print(x)
    LOG.write(str(x) + '\n')

def panel_checks():
    base = s[['act'] + CT].values
    region = pd.read_pickle('vdem.pkl').groupby('country_text_id').e_regionpol_6C.first()
    q = T.ppf(.975, s.year.nunique() - 1)
    say('TRACKING UNDER DEPENDENCE')
    for o in O:
        X, yv = M(base.astype(float)), M(s[o].values)
        B = np.linalg.pinv(X.T @ X); b = B @ X.T @ yv; e = yv - X @ b
        h = np.zeros((g2.max() + 1, X.shape[1])); np.add.at(h, g2, X * e[:, None])
        S = h.T @ h
        for l in (1, 2): w = h[l:].T @ h[:-l]; S = S + (1 - l / 3) * (w + w.T)
        se = np.sqrt((B @ S @ B)[0, 0] * len(h) / (len(h) - 1) * (n - 1) / (n - k0 - X.shape[1]))
        ry = pd.get_dummies(s.iso3.map(region).astype(int).astype(str) + '_' + s.year.astype(str), drop_first=True, dtype=float).values
        b2, s2 = fit(s[o].values, np.c_[base, ry])
        say(f'  {o:<18} Driscoll-Kraay {b[0]:.3f} [{b[0]-q*se:.3f}, {b[0]+q*se:.3f}]   region-year effects {b2[0]:.3f} [{b2[0]-q*s2[0]:.3f}, {b2[0]+q*s2[0]:.3f}]')

panel_checks()
full = s
setup = a1[a1.index('g1=pd.Categorical'):a1.index("print('MAIN (paper")]
setup = setup[:setup.index('base=')]
s = full[~full.year.isin([2020, 2021])].reset_index(drop=True)
with contextlib.redirect_stdout(io.StringIO()): exec(setup)
for o in O:
    b, se = fit(s[o].values, s[['act'] + CT].values)
    say(f'  {o:<18} without 2020-2021 {b[0]:.3f} [{b[0]-tc*se[0]:.3f}, {b[0]+tc*se[0]:.3f}]  n={n}')
s = full
say(f'\nDESCRIPTIVES n={len(s)}: mean, SD, within-country SD, minimum, maximum')
for v in O + ['act'] + A + D + CT:
    x = s[v]
    say(f"  {v:<24}{x.mean():9.3f}{x.std():9.3f}{(x - x.groupby(s.iso3).transform('mean')).std():9.3f}{x.min():9.3f}{x.max():9.3f}")

P = pickle.load(open('a3.pkl', 'rb'))
MODELS, SN = ['Ridge', 'Forest', 'GRU'], ['F2', 'F2+activity', 'F2+disinfo', 'F3 (both)']
F = {b: load(b) for b in range(1, 6)}
Yt, Y0 = {b: F[b]['Y_val'] for b in F}, {b: F[b]['Previous_val'] for b in F}
ID, YR = {b: F[b]['ISO_val'] for b in F}, {b: np.asarray(F[b]['Year_val']) for b in F}
pred = {(m, b, q): np.mean(P[m, b, q], 0) for m in MODELS for b in F for q in SN}
cs = np.unique(np.concatenate([ID[b] for b in F]))
W = np.random.default_rng(42).multinomial(len(cs), np.ones(len(cs)) / len(cs), 5000)
by = lambda x, i: pd.Series(x).groupby(pd.Categorical(i, cs), observed=False).sum().values
ci = lambda x: np.percentile(x, [2.5, 97.5])
PERIODS = (('2022-2024', [5]), ('all five periods', [1, 2, 3, 4, 5]))

say('\nDIEBOLD-MARIANO, clustered by country; positive t favours digital inputs')
for name, bs in PERIODS:
    i = np.concatenate([ID[b] for b in bs])
    for m in MODELS:
        for q in SN[1:]:
            d = np.concatenate([((Yt[b] - pred[m, b, 'F2']) ** 2 - (Yt[b] - pred[m, b, q]) ** 2).mean(1) for b in bs])
            g = pd.factorize(i)[0]; h = np.bincount(g, d - d.mean()); G = len(h)
            t = d.mean() / (np.sqrt((h ** 2).sum() * G / (G - 1)) / len(d))
            say(f'  {name:<17}{m:<7}{q:<12} t={t:+.2f} p={2 * T.sf(abs(t), G - 1):.3f}')

def caught(m, bs, q):
    H, E, i = [], [], []
    for b in bs:
        up, fc = Yt[b] - Y0[b], pred[m, b, q] - Y0[b]
        for y in np.unique(YR[b]):
            r = YR[b] == y; k = int(np.ceil(.1 * r.sum()))
            for o in range(3):
                e, f = np.zeros(r.sum()), np.zeros(r.sum())
                e[np.argsort(-up[r, o], kind='stable')[:k]] = 1; e *= up[r, o] > 0
                f[np.argsort(-fc[r, o], kind='stable')[:k]] = 1
                H.append(e * f); E.append(e); i.append(ID[b][r])
    i = np.concatenate(i)
    return by(np.concatenate(H), i), by(np.concatenate(E), i)

say('\nWATCHLIST: share of the largest 10% of rises found among the top 10% of forecast rises')
for name, bs in PERIODS:
    for m in MODELS:
        h0, e = caught(m, bs, 'F2')
        say(f'  {name:<17}{m:<7}history only {100 * h0.sum() / e.sum():.1f}% of {int(e.sum())}')
        for q in SN[1:]:
            h1, _ = caught(m, bs, q); lo, hi = ci(100 * (W @ (h1 - h0)) / (W @ e))
            say(f'      +{q:<12}{100 * h1.sum() / e.sum():.1f}%  change {100 * (h1 - h0).sum() / e.sum():+.1f} [{lo:+.1f}, {hi:+.1f}]')

def dist(m, b, q, o):
    r = np.sort(np.concatenate([Yt[c][:, o] - pred[m, c, q][:, o] for c in range(1, b)]))
    if len(r) > 400: r = np.quantile(r, (np.arange(400) + .5) / 400)
    return pred[m, b, q][:, o][:, None] + r

def score(m, bs, q):
    out = []
    for b in bs:
        for o in range(3):
            E = np.sort(dist(m, b, q, o), 1); y = Yt[b][:, o]; k = E.shape[1]; j = np.arange(1, k + 1)
            crps = np.abs(E - y[:, None]).mean(1) - (E * (2 * j - k - 1)).sum(1) / k ** 2
            lo, hi = np.quantile(E, [.05, .95], axis=1)
            pr = (E >= Y0[b][:, o][:, None] + .5).mean(1); ev = (y - Y0[b][:, o] >= .5) * 1.
            out.append(pd.DataFrame({'iso': ID[b], 'crps': crps, 'cover': (y >= lo) & (y <= hi), 'brier': (pr - ev) ** 2, 'pr': pr, 'ev': ev}))
    return pd.concat(out)

say('\nPROBABILITY FORECASTS: changes from history only, positive = better')
for name, bs in (('2022-2024', [5]), ('periods 2-5', [2, 3, 4, 5])):
    for m in MODELS:
        z0 = score(m, bs, 'F2')
        say(f'  {name:<12}{m:<7}CRPS {z0.crps.mean():.4f}  Brier {z0.brier.mean():.4f}  90% coverage {z0.cover.mean():.3f}  rises {int(z0.ev.sum())}')
        for q in SN[1:]:
            z1 = score(m, bs, q); t = f'      +{q:<12}'
            for k in ('crps', 'brier'):
                u0, u1 = by(z0[k].values, z0.iso), by(z1[k].values, z1.iso); lo, hi = ci(100 * (1 - (W @ u1) / (W @ u0)))
                t += f'{k} {100 * (1 - u1.sum() / u0.sum()):+.2f}% [{lo:+.2f}, {hi:+.2f}]  '
            say(t)
        z1 = score(m, bs, 'F3 (both)'); base = z0.ev.mean(); N = by(np.ones(len(z0)), z0.iso); t = '      value over base rate:'
        for c in (.05, .1, .2):
            x0, x1 = [by(np.where(z.pr > c, c, z.ev), z.iso) for z in (z0, z1)]; den = min(c, base) - base * c
            lo, hi = ci((W @ (x0 - x1)) / (W @ N) / den)
            t += f'  cost {c}: {(min(c, base) - x0.sum() / N.sum()) / den:+.3f} to {(min(c, base) - x1.sum() / N.sum()) / den:+.3f}, change [{lo:+.3f}, {hi:+.3f}]'
        say(t)
LOG.close()
print('\nsaved results/my_rerun/analysis8_decision_and_dependence.txt')
