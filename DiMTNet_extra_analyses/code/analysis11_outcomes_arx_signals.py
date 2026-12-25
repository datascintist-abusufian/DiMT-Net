# 1 Equivalence by outcome. 2 Panel ARX. 3 Shared and unique information. 4 Nonlinear planted signals.
# Needs a3.pkl from analysis3_separate_inputs.py, numpy, pandas and scikit-learn. No torch.
import os, sys, time, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
try: import numpy._core
except ImportError:
    import numpy.core
    for m in ('', '.multiarray', '.numeric'): sys.modules['numpy._core' + m] = sys.modules['numpy.core' + m]
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
B = os.path.abspath('../..') + '/journal_revision/06_ML_Benchmarks/'
OUT = '../results/my_rerun/'
REPS = {'Ridge': int(os.environ.get('RR', 200)), 'Boosting': int(os.environ.get('RB', 60))}
LOG = open(OUT + 'analysis11_outcomes_arx_signals.txt', 'w')
def say(x=''):
    print(x, flush=True); LOG.write(str(x) + '\n'); LOG.flush()
def load(b):
    f = B + ('Step33_Final_Matched_Evaluation/Step33A_Data/Step33A_Final_Matched_Arrays.npz' if b == 5 else f'Step32_Rolling_Origin/Fold_Data/Step32B_Fold{b}.npz')
    z = np.load(f, allow_pickle=False); return {k: z[k] for k in z.files}
ACT, DIS, CTR, HIS = [0, 1, 2], [3, 4, 5], list(range(6, 15)), [15, 16, 17]
O = ['political', 'societal', 'hate speech']; ADD = {'Activity': ACT, 'Disinformation': DIS, 'Both': ACT + DIS}
DD = {b: load(b) for b in range(1, 6)}; t0 = time.time()
def X(b, s, ix, last=False):  # values and missing-value masks, five years or the latest year only
    x = DD[b]['X_' + s][:, -1:, :] if last else DD[b]['X_' + s]
    x = x[:, :, list(ix) + [i + 18 for i in ix]]; return x.reshape(len(x), -1).astype(float)
names = sorted(set(sum([list(DD[b]['ISO_val']) for b in DD], []))); num = {c: i for i, c in enumerate(names)}; G = len(names)
W = np.random.default_rng(42).multinomial(G, np.ones(G) / G, size=5000).astype(float)
def boot(b, E):
    c = np.array([num[i] for i in DD[b]['ISO_val']]); S = np.zeros((G, E.shape[1])); np.add.at(S, c, E)
    return (W @ S) / (W @ np.bincount(c, minlength=G))[:, None]
rmse = lambda Y, P: np.sqrt(((Y - P) ** 2).mean(0))
q = lambda x, *p: np.quantile(x, p)

say('1. FORECAST GAINS BY OUTCOME (% of that outcome\'s persistence RMSE)')
A3 = pickle.load(open('a3.pkl', 'rb')); KEY = {'Activity': 'F2+activity', 'Disinformation': 'F2+disinfo', 'Both': 'F3 (both)'}; rows = []
for per, bl in (('2022-24', [5]), ('5 periods', [1, 2, 3, 4, 5])):
    new = []
    for f in ('Ridge', 'Forest', 'GRU'):
        for n in ADD:
            g, x = [], []
            for b in bl:
                Y = DD[b]['Y_val']; pr = rmse(Y, DD[b]['Previous_val'])
                pt = lambda k: np.mean([rmse(Y, p) for p in A3[f, b, k]], 0); bs = lambda k: np.mean([np.sqrt(boot(b, (Y - p) ** 2)) for p in A3[f, b, k]], 0)
                g.append(100 * (pt('F2') - pt(KEY[n])) / pr); x.append(100 * (bs('F2') - bs(KEY[n])) / pr)
            g, x = np.mean(g, 0), np.mean(x, 0)
            for j in range(3): new.append(dict(Period=per, Model=f, Added=n, Outcome=O[j], Gain=g[j], _x=x[:, j]))
    Z = np.max([np.abs(r['_x'] - r['_x'].mean()) / r['_x'].std(ddof=1) for r in new], 0); crit = np.quantile(Z, .95)
    for r in new:
        x = r.pop('_x'); se = x.std(ddof=1)
        r['lo90'], r['hi90'] = q(x, .05, .95); r['lo95'], r['hi95'] = q(x, .025, .975); r['simlo'], r['simhi'] = r['Gain'] - crit * se, r['Gain'] + crit * se
        r['gain1_excluded'] = r['hi90'] < 1; r['equivalent1'] = r['hi90'] < 1 and r['lo90'] > -1
    rows += new; N = pd.DataFrame(new)
    say(f'\n{per}: 1% gain excluded {N.gain1_excluded.sum()}/27, equivalent {N.equivalent1.sum()}/27, pointwise 95% above zero {(N.lo95 > 0).sum()}, simultaneous above zero {(N.simlo > 0).sum()}, critical value {crit:.2f}')
    say(N.drop(columns='Period').round(2).to_string(index=False))
pd.DataFrame(rows).to_csv(OUT + 'outcome_equivalence.csv', index=False)

say('\n2. PANEL ARX: next-year change on lagged outcomes and controls, with or without lagged digital indicators')
def arx(b, ix, last, fe):
    d = DD[b]; A, V, D = X(b, 'train', ix, last), X(b, 'val', ix, last), d['Delta_train'].astype(float)
    if not fe:
        A, V = np.c_[np.ones(len(A)), A], np.c_[np.ones(len(V)), V]; return d['Previous_val'] + V @ np.linalg.lstsq(A, D, rcond=1e-8)[0]
    iso, k = np.unique(d['ISO_train'], return_inverse=True); n = np.bincount(k)[:, None]
    mean = lambda M: np.column_stack([np.bincount(k, M[:, j]) for j in range(M.shape[1])]) / n
    mA, mD = mean(A), mean(D); c = np.linalg.lstsq(A - mA[k], D - mD[k], rcond=1e-8)[0]; a = mD - mA @ c
    at = {i: r for i, r in zip(iso, a)}; return d['Previous_val'] + V @ c + np.array([at.get(i, a.mean(0)) for i in d['ISO_val']])
rows = []
for last, fe in ((True, False), (True, True), (False, False), (False, True)):
    for n, dg in ADD.items():
        for per, bl in (('2022-24', [5]), ('5 periods', [1, 2, 3, 4, 5])):
            g, x, e0, e1, pp = [], [], [], [], []
            for b in bl:
                Y = DD[b]['Y_val']; a, c = arx(b, CTR + HIS, last, fe), arx(b, dg + CTR + HIS, last, fe); p = rmse(Y, DD[b]['Previous_val']).mean()
                e0.append(rmse(Y, a).mean()); e1.append(rmse(Y, c).mean()); pp.append(p); g.append(100 * (e0[-1] - e1[-1]) / p)
                x.append(100 * (np.sqrt(boot(b, (Y - a) ** 2)).mean(1) - np.sqrt(boot(b, (Y - c) ** 2)).mean(1)) / p)
            x = np.mean(x, 0); r = dict(Lags=1 if last else 5, Country_effects=fe, Added=n, Period=per, RMSE_history=np.mean(e0), RMSE_digital=np.mean(e1), RMSE_persistence=np.mean(pp), Gain=np.mean(g))
            r['lo95'], r['hi95'] = q(x, .025, .975); r['hi90'] = q(x, .95)[0]; rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT + 'panel_arx.csv', index=False); say(T.round(4).to_string(index=False))

say('\n3. SHARED AND UNIQUE INFORMATION: out-of-sample R2 for the next-year level and for the change')
rows = []
def pred(f, b, ix, lev):
    d = DD[b]; t = d['Y_train'] if lev else d['Delta_train']; m = Ridge(alpha=10, solver='svd') if f == 'Ridge' else RandomForestRegressor(300, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)
    p = m.fit(X(b, 'train', ix), t).predict(X(b, 'val', ix)); return p if lev else d['Previous_val'] + p
for f in ('Ridge', 'Forest'):
    for lev in (True, False):
        for per, bl in (('2022-24', [5]),) + ((('5 periods', [1, 2, 3, 4, 5]),) if f == 'Ridge' else ()):
            pt, bs = [], []
            for b in bl:
                Y = DD[b]['Y_val']; ref = np.broadcast_to(DD[b]['Y_train'].mean(0), Y.shape) if lev else DD[b]['Previous_val']
                P = [pred(f, b, ix, lev) for ix in (HIS, ACT + DIS, ACT + DIS + HIS)]
                pt.append([1 - ((Y - p) ** 2).mean(0) / ((Y - ref) ** 2).mean(0) for p in P]); den = boot(b, (Y - ref) ** 2); bs.append([1 - boot(b, (Y - p) ** 2) / den for p in P])
            h, d, a = np.mean(pt, 0); H, D_, A_ = np.mean(bs, 0)
            for j in range(3):
                r = dict(Model=f, Target='level' if lev else 'change', Period=per, Outcome=O[j], History=h[j], Digital=d[j], Both=a[j], Unique_digital=a[j] - h[j])
                r['ud_lo'], r['ud_hi'] = q((A_ - H)[:, j], .025, .975); r.update(Unique_history=a[j] - d[j], Shared=h[j] + d[j] - a[j]); rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT + 'information_shares.csv', index=False); say(T.round(4).to_string(index=False)); say(f'{time.time() - t0:.0f} s')

say('\n4. PLANTED SIGNALS BY SHAPE, 2022-24 (share of signals detected; gain in % of persistence RMSE)')
d = DD[5]; F2, F3 = CTR + HIS, ACT + DIS + CTR + HIS; a, v, A, V = X(5, 'train', F2), X(5, 'val', F2), X(5, 'train', F3), X(5, 'val', F3)
dt, dv = d['X_train'][:, -1, :6].astype(float), d['X_val'][:, -1, :6].astype(float); L = np.c_[np.ones(len(a)), a]; c = np.linalg.lstsq(L, dt, rcond=1e-8)[0]
rt, rv = dt - L @ c, dv - np.c_[np.ones(len(v)), v] @ c; rv, rt = rv / rt.std(0), rt / rt.std(0)  # digital indicators net of history and controls
dem_t, dem_v = d['X_train'][:, -1, 13], d['X_val'][:, -1, 13]; cut = np.median(dem_t); sd = d['Delta_train'].std(0); W2 = W[:2000]; code = np.array([num[i] for i in d['ISO_val']])
def shape(k, w, u):
    s, e = rt @ w, rv @ w
    if k == 'threshold': z = np.quantile(s, .8); return (s > z) * 1., (e > z) * 1.   # only the top fifth matters
    if k == 'interaction': return s * (rt @ u), e * (rv @ u)                          # product of two indicators
    if k == 'democracies only': return s * (dem_t > cut), e * (dem_v > cut)          # signal in half of the sample
    return s, e
def fit(f, M, D, Z):
    if f == 'Ridge': return Ridge(alpha=10, solver='svd').fit(M, D).predict(Z)
    return np.column_stack([HistGradientBoostingRegressor(max_iter=300, learning_rate=.02, max_leaf_nodes=7, l2_regularization=10, early_stopping=False, random_state=42).fit(M, D[:, j]).predict(Z) for j in range(3)])
def br(E):
    S = np.zeros((G, 3)); np.add.at(S, code, E); return np.sqrt((W2 @ S) / (W2 @ np.bincount(code, minlength=G))[:, None]).mean(1)
rows = []
for f in ('Ridge', 'Boosting'):
    for k in ('linear', 'threshold', 'interaction', 'democracies only'):
        for share in (.05, .10, .20):
            rng = np.random.default_rng(7); o = []
            for _ in range(REPS[f]):
                w, u = rng.standard_normal(6), rng.standard_normal(6); s, e = shape(k, w, u); m, z = s.mean(), s.std(); s, e = (s - m) / z, (e - m) / z
                c = np.sqrt(share / (1 - share)) * sd * rng.choice([-1, 1], 3); D, Y = d['Delta_train'] + c * s[:, None], d['Y_val'] + c * e[:, None]; Q = d['Previous_val']
                p0, p1 = Q + fit(f, a, D, v), Q + fit(f, A, D, V); o.append((np.quantile(br((Y - p0) ** 2) - br((Y - p1) ** 2), .025) > 0, 100 * (rmse(Y, p0).mean() - rmse(Y, p1).mean()) / rmse(Y, Q).mean()))
            o = np.array(o, float); rows.append(dict(Model=f, Shape=k, Share=share, Repetitions=len(o), Detected=o[:, 0].mean(), Mean_gain=o[:, 1].mean())); pd.DataFrame(rows).to_csv(OUT + 'planted_signal_shapes.csv', index=False)
            say(f'{f:<9}{k:<18}{share:>5.0%}  detected {o[:, 0].mean():5.1%}  mean gain {o[:, 1].mean():+.2f}%  ({time.time() - t0:.0f} s)')
say('FINISHED'); LOG.close()
