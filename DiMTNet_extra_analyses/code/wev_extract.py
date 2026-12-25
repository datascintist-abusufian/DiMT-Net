import glob, os, re
import numpy as np, pandas as pd
from collections import Counter, defaultdict
os.makedirs('.', exist_ok=True)
KEY = ['COUNTRY', 'YEAR', 'STUDYID']
RATED = ['PARTY', 'LEADER', 'LR_PARTY', 'PTV']
cols = list(pd.read_csv('WEV.csv', nrows=0, encoding='latin1').columns)
multi = [c for c in cols if re.search(r'_\d+$', c) and 'PRESI' not in c]
single = [c for c in cols if c not in multi + KEY + ['ID', 'CNAME']]
words = {}

def num(s, k):
    v = pd.to_numeric(s, errors='coerce')
    for w in s[v.isna() & s.notna()].unique():
        x = w.lower()
        low = x.startswith(('left', 'extreme left', 'very unlikely', 'strongly dislike'))
        high = x.startswith(('right', 'extreme right', 'very likely', 'strongly like'))
        words[k, w] = 0.0 if low else 10.0 if high else np.nan
        v[s == w] = words[k, w]
    return v if k == 'AGE' else v.where((v >= 0) & (v <= 10))

total, ans, stat, asked, share = Counter(), Counter(), {}, Counter(), {}
for ch in pd.read_csv('WEV.csv', dtype=str, encoding='latin1', chunksize=30000):
    ch = ch.mask(ch.apply(lambda s: s.str.match(r'^\.[a-z]?$', na=False)))
    for st, d in ch.groupby(KEY):
        total[st] += len(d)
        for c, n in d.notna().sum().items():
            asked[st, c] += int(n)
        for c in single:
            if c != 'AGE':
                t = d[c].dropna().str.replace(r'\.0+$', '', regex=True)
                for a, n in t.value_counts().items():
                    ans[st + (c, a)] += int(n)
        for c in ['AGE', 'LR_SELF'] + [c for c in multi if c.rsplit('_', 1)[0] in RATED]:
            x = num(d[c], re.sub(r'_\d+$', '', c)).dropna()
            if len(x):
                stat[st + (c,)] = stat.get(st + (c,), 0) + np.array([len(x), x.sum(), (x**2).sum()])
        for c in multi:
            if c.startswith('SHARE') and d[c].notna().any():
                share[st + (c.replace('SHARE', 'PARTY'),)] = d[c].dropna().iloc[0]

den = Counter()
for k, n in ans.items():
    den[k[:4]] += n
N = ['country', 'year', 'studyid', 'variable']
A = pd.DataFrame([[*k, n, round(n / den[k[:4]], 5)] for k, n in ans.items()], columns=N + ['answer', 'n', 'share'])
A.sort_values(N).to_csv('answers_by_election.csv', index=False)
R = []
for k, (n, s, q) in stat.items():
    m = s / n
    R.append([*k, int(n), round(m, 5), round(np.sqrt(max(q / n - m * m, 0) * n / max(n - 1, 1)), 5), share.get(k)])
pd.DataFrame(R, columns=N + ['n', 'mean', 'sd', 'vote_share']).sort_values(N).to_csv('averages_by_election.csv', index=False)
V = []
for c in single + multi:
    st = [s for s in total if asked[s, c]]
    new = [s for s in st if int(s[1]) >= 2000]
    V.append([c, len(st), len(new), len({s[0] for s in new}), ' '.join(sorted({s[1] for s in st}))])
V = pd.DataFrame(V, columns=['variable', 'studies', 'studies_since_2000', 'countries_since_2000', 'years'])
V.to_csv('variables.csv', index=False)
for f in glob.glob('[!.~]*.xlsx'):
    for name, t in pd.read_excel(f, sheet_name=None, header=None).items():
        t.to_csv('' + re.sub(r'\W+', '_', f[:-5] + '_' + str(name)) + '.csv', index=False, header=False)
if os.path.exists('Codebook.pdf'):
    from pypdf import PdfReader
    open('Codebook.txt', 'w').write('\n'.join(p.extract_text() or '' for p in PdfReader('Codebook.pdf').pages))
print('voters', sum(total.values()), ' surveys', len(total))
print(V[V.variable.isin(single)].iloc[:, :4].to_string(index=False))
print('words read as numbers:', words)
for v in ['INTERNET', 'FACEBOOK_USE', 'FACEBOOK_POL', 'TRUST', 'INTEREST']:
    print(v, dict(A[(A.variable == v) & (A.year.astype(int) >= 2000)].groupby('answer').n.sum()))
print('saved:', sorted(os.listdir('.')))
