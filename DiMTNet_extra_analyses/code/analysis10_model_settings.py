# Do the forecasting conclusions depend on model settings?
# 1. Repeat history+controls versus history+controls+digital under many settings.
# 2. Let each input set choose its own settings using 2010-2021 only, then test on 2022-24.
exec(open('common.py').read())
import warnings; warnings.filterwarnings("ignore")
import itertools, pickle  # progress is saved in a10_saved.pkl, so the run can be stopped and restarted
from sklearn.ensemble import HistGradientBoostingRegressor
SETS2 = {'History': C, 'Activity': ACT + C, 'Disinformation': DIS + C, 'Both': ACT + DIS + C}
GRID = [('Ridge', dict(alpha=a)) for a in (0.1, 1, 10, 100, 1000, 10000)]
GRID += [('Forest', dict(max_depth=m, min_samples_leaf=l, max_features=f)) for m, l, f in itertools.product((5, 10, None), (5, 20), (1.0, 1 / 3))]
GRID += [('Boosting', dict(learning_rate=r, max_leaf_nodes=l, l2_regularization=p)) for r, l, p in itertools.product((0.02, 0.05, 0.10), (7, 15), (1.0, 10.0))]
GRID += [('GRU', dict(h=h, layers=l, lr=r)) for h, l, r in ((16, 1, .001), (32, 1, .001), (64, 1, .001), (32, 2, .001), (64, 2, .001), (128, 2, .001), (64, 2, .0003), (64, 2, .003))]
SEEDS = [42, 123, 2024]
DD = {b: load(b) for b in range(1, 6)}

def flat(b, s, ix):
    x = select_features(DD[b][s], ix); return x.reshape(len(x), -1).astype(float)

def classic(f, p, b, ix):
    d = DD[b]; A, V, D, Q = flat(b, 'X_train', ix), flat(b, 'X_val', ix), d['Delta_train'], d['Previous_val']
    if f == 'Ridge': return Q + Ridge(solver='svd', **p).fit(A, D).predict(V)
    if f == 'Forest': return Q + RandomForestRegressor(300, random_state=42, n_jobs=-1, **p).fit(A, D).predict(V)
    return Q + np.column_stack([HistGradientBoostingRegressor(max_iter=300, early_stopping=False, random_state=42, **p).fit(A, D[:, j]).predict(V) for j in range(3)])

def neural(p, b, ix):
    global HIDDEN, LAYERS, LR
    HIDDEN, LAYERS, LR = p['h'], p['layers'], p['lr']
    d = DD[b]; yr = d['Year_train']; fit = yr < yr.max(); out = []
    q = select_features(internal_preprocessing(d['X_train'], d['Training_mean'], d['Training_std'], fit)[0], ix)
    for s in SEEDS:
        e = train_network(q[fit], d['Delta_train'][fit], d['Aux_train'][fit], s, False, 100, (q[~fit], d['Y_train'][~fit], d['Previous_train'][~fit]))[1]
        r = train_network(select_features(d['X_train'], ix), d['Delta_train'], d['Aux_train'], s, False, e)
        out.append(predict_network(r[0], select_features(d['X_val'], ix), d['Previous_val'], r[3]))
    return np.mean(out, 0)

names = sorted(set(sum([list(DD[b]['ISO_val']) for b in DD], []))); ix_ = {c: i for i, c in enumerate(names)}; G = len(names)
W = np.random.default_rng(42).multinomial(G, np.ones(G) / G, size=5000).astype(float)
def boot(b, P):
    code = np.array([ix_[c] for c in DD[b]['ISO_val']]); S = np.zeros((G, 3)); np.add.at(S, code, (DD[b]['Y_val'] - P) ** 2)
    return np.sqrt((W @ S) / (W @ np.bincount(code, minlength=G))[:, None]).mean(1)

if __name__ == '__main__':
    t0 = time.time(); E, BS = {}, {}; CACHE = 'a10_saved.pkl'; SAVED = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}
    pers = {b: rm(DD[b]['Y_val'], DD[b]['Previous_val']) for b in DD}
    for f, p in GRID:
        k = f + ' ' + ' '.join(f'{a}={round(v, 4) if isinstance(v, float) else v}' for a, v in p.items())
        if k in SAVED: # finished earlier: read it back
            e, x = SAVED[k]
            for n in SETS2:
                BS[k, n] = x[n]
                for b in range(1, 6): E[k, n, b] = e[n, b]
            print(k, 'loaded', flush=True); continue
        for n, ix in SETS2.items():
            for b in range(1, 6):
                P = neural(p, b, ix) if f == 'GRU' else classic(f, p, b, ix)
                E[k, n, b] = rm(DD[b]['Y_val'], P)
                if b == 5: BS[k, n] = boot(5, P)
        SAVED[k] = ({(n, b): E[k, n, b] for n in SETS2 for b in range(1, 6)}, {n: BS[k, n] for n in SETS2}); pickle.dump(SAVED, open(CACHE, 'wb'))
        print(k, round(time.time() - t0), 's', flush=True)
    keys = list(dict.fromkeys(k for k, _, _ in E)); rows = []
    for k in keys:
        for n in ('Activity', 'Disinformation', 'Both'):
            x = BS[k, 'History'] - BS[k, n]; l9, h9 = np.quantile(x, [.05, .95]); lo, hi = np.quantile(x, [.025, .975]); u = 100 / pers[5]
            rows.append(dict(Family=k.split()[0], Setting=k, Added=n, RMSE_history=E[k, 'History', 5], RMSE_digital=E[k, n, 5],
                Gain_pct=u * (E[k, 'History', 5] - E[k, n, 5]), lo95=u * lo, hi95=u * hi, lo90=u * l9, hi90=u * h9,
                Mean5_gain_pct=np.mean([100 * (E[k, 'History', b] - E[k, n, b]) / pers[b] for b in range(1, 6)]),
                History_vs_persistence_pct=u * (pers[5] - E[k, 'History', 5])))
    T = pd.DataFrame(rows); T.to_csv('model_settings.csv', index=False)
    print('\npersistence RMSE 2022-24', round(pers[5], 5), '| settings', len(keys), '| contrasts', len(T))
    print('\nA. By family and added input: gain as % of persistence RMSE, 2022-24')
    print(T.groupby(['Family', 'Added'], sort=False).agg(settings=('Setting', 'size'), min_gain=('Gain_pct', 'min'), median=('Gain_pct', 'median'), max_gain=('Gain_pct', 'max'),
        max_hi90=('hi90', 'max'), gain1_excluded=('hi90', lambda x: int((x < 1).sum())), lo95_above0=('lo95', lambda x: int((x > 0).sum()))).round(3).to_string())
    print('\nAny lower 95% limit above zero:'); print(T[T.lo95 > 0][['Setting', 'Added', 'Gain_pct', 'lo95', 'hi95', 'Mean5_gain_pct', 'RMSE_digital']].round(4).to_string())
    print('\nUpper 90% limit of 1% or more:'); print(T[T.hi90 >= 1][['Setting', 'Added', 'Gain_pct', 'hi90', 'RMSE_digital']].round(4).to_string())
    print('\nB. Settings chosen on 2010-2021 separately for each input set, tested on 2022-24')
    out = []
    for f in ('Ridge', 'Forest', 'Boosting', 'GRU', 'Any'):
        ks = [k for k in keys if f == 'Any' or k.startswith(f)]
        best = {n: min(ks, key=lambda k: np.mean([E[k, n, b] / pers[b] for b in range(1, 5)])) for n in SETS2}
        for n in ('Activity', 'Disinformation', 'Both'):
            x = BS[best['History'], 'History'] - BS[best[n], n]; u = 100 / pers[5]
            out.append(dict(Family=f, Added=n, History_setting=best['History'], Digital_setting=best[n], RMSE_history=E[best['History'], 'History', 5], RMSE_digital=E[best[n], n, 5],
                Gain_pct=u * (E[best['History'], 'History', 5] - E[best[n], n, 5]), lo95=u * np.quantile(x, .025), hi95=u * np.quantile(x, .975), lo90=u * np.quantile(x, .05), hi90=u * np.quantile(x, .95)))
    U = pd.DataFrame(out); U.to_csv('model_settings_tuned.csv', index=False); print(U.round(5).to_string())
    print('\nBest RMSE over all settings (2022-24):', {n: (min(keys, key=lambda k: E[k, n, 5]), round(min(E[k, n, 5] for k in keys), 5)) for n in SETS2}, '\n', round(time.time() - t0), 's')
