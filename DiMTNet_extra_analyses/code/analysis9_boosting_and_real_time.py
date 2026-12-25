# 1. Gradient boosting with the same matched inputs as the other models.
# 2. Real-time test: forecast each year with only the V-Dem release available at the time.
# Needs vdem.pkl (V-Dem v16) and V12.RData to V15.RData in the folder vintages.
exec(open('common.py').read())
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingRegressor
SEEDS = [42, 123, 2024, 1, 2, 3, 4, 5, 6, 7]
RAW = ['v2smonex', 'v2smcamp', 'v2smorgavgact', 'v2smgovdom', 'v2smpardom', 'v2smfordom', 'v2cacamps', 'v2smpolsoc', 'v2smpolhate']
SIGN = np.array([1, 1, 1, -1, -1, -1, 1, -1, -1.])   # higher = more activity, disinformation or polarisation
IN = {'History': [6, 7, 8], '+Activity': [0, 1, 2, 6, 7, 8], '+Disinformation': [3, 4, 5, 6, 7, 8], '+Both': list(range(9))}

def boost(A, D, B):
    return np.stack([HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1., random_state=42)
                     .fit(A, D[:, j]).predict(B) for j in range(D.shape[1])], 1)

def vintage(v):
    f = f'vintages/v{v}.pkl'
    if v == 16: d = pd.read_pickle('vdem.pkl')
    elif os.path.exists(f): d = pd.read_pickle(f)
    else:
        d = list(pyreadr.read_r(f'vintages/V{v}.RData').values())[0]
        d = d.loc[d.year >= 2000, ['country_text_id', 'year'] + RAW]; d.to_pickle(f)
    d = d[d.year >= 2000]; x = d[RAW] * SIGN
    x.index = pd.MultiIndex.from_arrays([d.country_text_id.astype(str), d.year.astype(int)]); return x

def build(y):
    """Training sequences and forecast inputs for year y, from the release published early in y."""
    w = vintage(y - 2010); last = w.index.get_level_values(1).max(); assert last == y - 1
    U = w.unstack(); ids = U.index.values; at = lambda k: U.xs(k, axis=1, level=1)[RAW].values
    X, Y, yr = [], [], []
    for t in range(2005, y):
        q = np.stack([at(k) for k in range(t - 5, t)], 1); z = at(t)[:, 6:]
        ok = ~np.isnan(q).any((1, 2)) & ~np.isnan(z).any(1); X.append(q[ok]); Y.append(z[ok]); yr.append(np.full(ok.sum(), t))
    X, Y, yr = map(np.concatenate, (X, Y, yr))
    N = np.stack([at(k) for k in range(y - 5, y)], 1)
    truth = lambda v: vintage(v)[RAW[6:]].unstack().xs(y, axis=1, level=1)[RAW[6:]].reindex(ids).values
    T1, T2 = truth(y - 2009), truth(16)                          # first published value, latest value
    ok = ~np.isnan(N).any((1, 2)) & ~np.isnan(T1).any(1) & ~np.isnan(T2).any(1)
    m, s = X.reshape(-1, 9).mean(0), X.reshape(-1, 9).std(0); f = lambda q: ((q - m) / s).astype(np.float32)
    return f(X), Y, X[:, -1, 6:], yr, f(N[ok]), N[ok][:, -1, 6:], T1[ok], T2[ok], ids[ok]

def gru(a):
    y, s, n = a; X, Y, P0, yr, Z, Q, _, _, _ = build(y); ix = IN[n]; c = np.ascontiguousarray; D = Y - P0; f = yr < y - 1; q = X[:, :, ix]
    _, e, _, _, _ = train_network(c(q[f]), D[f], D[f], s, False, 100, (c(q[~f]), Y[~f], P0[~f]))
    m, _, _, sc, _ = train_network(c(q), D, D, s, False, e)
    return y, n, predict_network(m, c(Z[:, :, ix]), Q, sc)

def gains(L, base, iso, names, scale):
    """L: model -> country-year squared errors (records x 3, averaged over seeds as RMSE); simultaneous country bootstrap."""
    cs = np.unique(iso); W = np.random.default_rng(42).multinomial(len(cs), np.ones(len(cs)) / len(cs), 5000).astype(float)
    N = pd.Series(1., iso).groupby(level=0).sum().reindex(cs).values
    def r(e):
        c = pd.DataFrame(e, index=iso).groupby(level=0).sum().reindex(cs).values
        return np.sqrt(c.sum(0) / N.sum()).mean(), np.sqrt((W @ c) / (W @ N)[:, None]).mean(1)
    R = {k: [np.mean([r(e)[0] for e in v]), np.mean([r(e)[1] for e in v], 0)] for k, v in L.items()}
    G = {k: (R[base(k)][0] - R[k][0], R[base(k)][1] - R[k][1]) for k in names}
    cr = np.quantile(np.max([abs(b - b.mean()) / b.std() for _, b in G.values()], 0), .95)
    return R, {k: (100 * g / scale, 100 * (g - cr * b.std()) / scale, 100 * (g + cr * b.std()) / scale) for k, (g, b) in G.items()}

if __name__ == '__main__':
    LOG = open('../results/my_rerun/analysis9_boosting_and_real_time.txt', 'w')
    def say(x=''): print(x, flush=True); LOG.write(str(x) + '\n')
    say('1. MATCHED GRADIENT BOOSTING (percentage gain relative to persistence RMSE, simultaneous 95% intervals)')
    PER = {1: '2010-2012', 2: '2013-2015', 3: '2016-2018', 4: '2019-2021', 5: '2022-2024'}
    for b in range(1, 6):
        d = load(b); L = {}
        for n, ix in SETS.items():
            A, V = [select_features(d[k], ix).reshape(len(d[k]), -1) for k in ('X_train', 'X_val')]
            L[n] = [(d['Y_val'] - d['Previous_val'] - boost(A, d['Delta_train'], V)) ** 2]
        p = np.sqrt(((d['Y_val'] - d['Previous_val']) ** 2).mean(0)).mean()
        res, G = gains(L, lambda k: 'F2', d['ISO_val'], [k for k in SETS if k != 'F2'], p)
        say(f"  {PER[b]}  persistence {p:.4f}  boosting, history and controls {res['F2'][0]:.4f}")
        for k, g in G.items(): say(f'      {k:<14} RMSE {res[k][0]:.4f}  gain {g[0]:+.2f}% [{g[1]:+.2f}, {g[2]:+.2f}]')
    YS = [2022, 2023, 2024, 2025]; E = {y: build(y) for y in YS}
    say('\n2. REAL-TIME FORECASTS from the V-Dem release available at the time')
    for y in YS: say(f'  {y}: release v{y - 2010}, {len(E[y][0])} training sequences, {len(E[y][8])} countries; mean absolute revision by v16 {np.abs(E[y][6] - E[y][7]).mean():.3f}')
    F = {}
    for y in YS:
        X, Y, P0, yr, Z, Q, *_ = E[y]
        for n, ix in IN.items():
            A, V, D = X[:, :, ix].reshape(len(X), -1), Z[:, :, ix].reshape(len(Z), -1), Y - P0
            F['Ridge', n, y] = [Q + Ridge(alpha=10, solver='svd').fit(A, D).predict(V)]
            F['Forest', n, y] = [Q + RandomForestRegressor(300, max_depth=10, min_samples_leaf=5, max_features=1.0, random_state=42, n_jobs=-1).fit(A, D).predict(V)]
            F['Boosting', n, y] = [Q + boost(A, D, V)]
    with Pool(2) as pool:
        for y, n, q in pool.imap(gru, [(y, s, n) for y in YS for n in IN for s in SEEDS]): F.setdefault(('GRU', n, y), []).append(q)
    iso = np.concatenate([E[y][8] for y in YS]); MD = ['Ridge', 'Forest', 'Boosting', 'GRU']
    for lab, j in (('first published value', 6), ('latest value, v16', 7)):
        e = {(m, n): [np.concatenate([(E[y][j] - F[m, n, y][s]) ** 2 for y in YS]) for s in range(len(F[m, n, 2022]))] for m in MD for n in IN}
        p = np.sqrt(np.concatenate([(E[y][j] - E[y][5]) ** 2 for y in YS]).mean(0)).mean()
        res, G = gains(e, lambda k: (k[0], 'History'), iso, [(m, n) for m in MD for n in IN if n != 'History'], p)
        say(f'  Target: {lab}. {len(iso)} forecasts. Persistence RMSE {p:.4f}')
        for m in MD:
            say(f"    {m:<9} history only RMSE {res[m, 'History'][0]:.4f}")
            for n in list(IN)[1:]: g = G[m, n]; say(f'        {n:<16} gain {g[0]:+.2f}% [{g[1]:+.2f}, {g[2]:+.2f}]')
    LOG.close(); print('\nsaved results/my_rerun/analysis9_boosting_and_real_time.txt')
