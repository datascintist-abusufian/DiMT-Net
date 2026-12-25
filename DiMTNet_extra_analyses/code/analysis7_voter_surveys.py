# Voter surveys as a second outcome: agreement, tracking and warning by election.
# Needs vdem.pkl (extract_vdem.py) and the wev_*.csv files in ../second-data.
import io, contextlib
a = open('analysis1_rater_and_uncertainty.py').read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(a[:a.index("base=s[['act']")])
W = '../second-data/'
LOG = open(W + 'analysis7_voter_surveys.txt', 'w')

def say(x=''):
    print(x)
    LOG.write(str(x) + '\n')

ISO = {'Austria': 'AUT', 'Belgium': 'BEL', 'Denmark': 'DNK', 'Finland': 'FIN', 'France': 'FRA', 'Germany': 'DEU', 'Greece': 'GRC', 'Ireland': 'IRL',
       'Italy': 'ITA', 'Netherlands': 'NLD', 'Norway': 'NOR', 'Portugal': 'PRT', 'Spain': 'ESP', 'Sweden': 'SWE', 'Switzerland': 'CHE', 'United Kingdom': 'GBR'}
Y = ['party_weighted', 'party_unweighted', 'leader_weighted']
w = pd.read_csv(W + 'wev_election_polarisation.csv')
x = pd.read_csv(W + 'wev_election_extra.csv')[['STUDYID', 'INTERNET', 'lr_sd']]
w = w.merge(x, left_on='studyid', right_on='STUDYID')
w['iso3'] = w.country.map(ISO)
w = w[w.year >= 2000].groupby(['iso3', 'year'])[Y + ['INTERNET', 'lr_sd']].mean().reset_index()  # two surveys in one year are averaged
m = w.merge(p[['iso3', 'year', 'act'] + O].drop_duplicates(['iso3', 'year']), on=['iso3', 'year'], how='left')
m = m.sort_values(['iso3', 'year']).reset_index(drop=True)
say(f'elections {len(m)}, missing V-Dem activity {int(m.act.isna().sum())}')
z = lambda v: (v - v.mean()) / v.std(ddof=0)

def reg(d, y, xname, kind='trend', scale=True, B=9999):
    d = d.dropna(subset=[y, xname])
    d = d[d.groupby('iso3').iso3.transform('size') > 1]
    F = pd.get_dummies(d.iso3, dtype=float).values
    if kind == 'trend': F = np.c_[F, (d.year - 2010) / 10]
    if kind == 'years': F = np.c_[F, pd.get_dummies(d.year, drop_first=True, dtype=float).values]
    U, S, _ = np.linalg.svd(F, full_matrices=False)
    U = U[:, S > 1e-9 * S[0]]
    res = lambda v: v - U @ (U.T @ v)
    yy, xx = res((z(d[y]) if scale else d[y]).values), res(z(d[xname]).values)
    g = pd.factorize(d.iso3)[0]; G = g.max() + 1; I = np.eye(G)[g]; n = len(d); k = U.shape[1] + 1
    def est(v):
        b = xx @ v / (xx @ xx)
        c = I.T @ (xx * (v - b * xx))
        return b, np.sqrt((c ** 2).sum() * G / (G - 1) * (n - 1) / (n - k)) / (xx @ xx)
    b, se = est(yy)
    sign = np.random.default_rng(42).choice([-1., 1.], (B, G))
    hit = 0
    for q in sign:  # wild cluster bootstrap with the null imposed
        bb, ss = est(res(yy * q[g]))
        hit += abs(bb / ss) >= abs(b / se)
    c = T.ppf(.975, G - 1)
    return n, G, b, b - c * se, b + c * se, (hit + 1) / (B + 1), se

def show(label, d, y, xname, kind='trend', scale=True):
    r = reg(d, y, xname, kind, scale)
    say(f'  {label:<52} n={r[0]} G={r[1]}  {r[2]:+.3f} [{r[3]:+.3f}, {r[4]:+.3f}]  p={r[5]:.3f}')
    return r

mm = m[m.party_weighted.notna()]
mm = mm[mm.groupby('iso3').iso3.transform('size') > 1].copy()
say('\nAGREEMENT: voter score on expert rating')
for o in O: show('party ratings ~ ' + o, m, Y[0], o)
for o in O: show('leader ratings ~ ' + o, m, Y[2], o)
say('\nTRACKING: voter score on activity')
r = show('party ratings, weighted (main)', m, Y[0], 'act')
show('party ratings, weighted, no trend', m, Y[0], 'act', 'none')
show('party ratings, weighted, year effects', m, Y[0], 'act', 'years')
show('party ratings, unweighted', m, Y[1], 'act')
show('leader ratings, weighted', m, Y[2], 'act')
say(f'  slope detectable with 80% power: {r[6] * (T.ppf(.975, r[1] - 1) + T.ppf(.8, r[1] - 1)):.2f} SD')
say('\nSAME ELECTIONS: expert rating on activity')
for o in O: show(o, mm, o, 'act')
say('\nDIFFERENCE: expert slope minus voter slope')
for o in O:
    mm['gap'] = z(mm[o]) - z(mm[Y[0]])
    show(o, mm, 'gap', 'act', 'trend', False)
say('\nOTHER ELECTION-LEVEL TESTS')
q = m[~((m.iso3 == 'GRC') & (m.year == 2004))]
show('left-right spread ~ activity', m, 'lr_sd', 'act')
show('party ratings ~ share online, excluding Greece 2004', q, Y[0], 'INTERNET')
show('party ratings ~ share online, all', m, Y[0], 'INTERNET')
show('activity ~ share online, no trend, excl. Greece 2004', q, 'act', 'INTERNET', 'none')
show('activity ~ share online, trend, excl. Greece 2004', q, 'act', 'INTERNET')
say(f"  correlation of activity and share online: {q[['act', 'INTERNET']].corr().iloc[0, 1]:.3f}")
say('\nWARNING: next election, leaving out one country at a time')
rng = np.random.default_rng(42)
for y in Y:
    d = m.dropna(subset=[y]).copy()
    for v in (y, 'act'): d['L_' + v] = d.groupby('iso3')[v].shift(1)
    d = d.dropna(subset=['L_' + y]); g = d.iso3.values; t = d[y].values; n = len(d)
    def cv(cols):
        X = np.c_[np.ones(n), d[cols].values] if cols else np.ones((n, 1)); out = np.empty(n)
        for c in np.unique(g):
            out[g == c] = X[g == c] @ np.linalg.lstsq(X[g != c], t[g != c], rcond=None)[0]
        return (t - out) ** 2
    e0, e1, e2 = cv(['L_' + y]), cv(['L_' + y, 'L_act']), cv([])
    ix = [np.where(g == c)[0] for c in np.unique(g)]; bs = []
    for _ in range(5000):
        i = np.concatenate([ix[j] for j in rng.integers(0, len(ix), len(ix))])
        bs.append(100 * (1 - np.sqrt(e1[i].mean() / e0[i].mean())))
    say(f'  {y:<18} pairs {n}  RMSE: mean of others {np.sqrt(e2.mean()):.4f}, past score {np.sqrt(e0.mean()):.4f}, plus activity {np.sqrt(e1.mean()):.4f};'
        f'  reduction {100 * (1 - np.sqrt(e1.mean() / e0.mean())):+.2f}% [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]')
LOG.close()
print('\nsaved second-data/analysis7_voter_surveys.txt')
