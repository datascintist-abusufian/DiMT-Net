"""Voter (affective) polarisation per election from the West European Voter data.

Usage:  python wev_build.py WEV.csv
Writes: wev_election_polarisation.csv  (one row per election study)
        wev_build_log.txt              (labels found and how each was read)

Polarisation = spread of one respondent's 0-10 ratings across parties
(Wagner 2021), averaged over respondents in the study.
  *_unweighted : every rated party counts equally
  *_weighted   : parties count by vote share, rescaled over the parties rated
Respondents need at least two rated parties. No individual data is written out.
"""
import re
import sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

K = 23
SRC = sys.argv[1] if len(sys.argv) > 1 else 'WEV.csv'
KEYS = ['COUNTRY', 'CNAME', 'YEAR', 'STUDYID']
SHARE = [f'SHARE_{i}' for i in range(1, K + 1)]
EXTRA = ['INTERNET', 'FACEBOOK_USE', 'FACEBOOK_POL']
LOW = re.compile(r'dislike|negative|worst|antipath|unsympath|cold|unfavou?rable|lowest|very bad', re.I)
HIGH = re.compile(r'like|positive|best|sympath|warm|favou?rable|highest|very good', re.I)
MISSING = re.compile(r"don.?t know|\bdk\b|refus|no answer|not asked|missing|haven.?t heard|no opinion|\bn/?a\b", re.I)

labels = {'PARTY': Counter(), 'LEADER': Counter()}
reading = {}


def read_label(s):
    if MISSING.search(s):
        return np.nan, 'missing'
    m = re.match(r'^\s*(\d+(?:\.\d+)?)\b', s)          # e.g. "10 - like a lot"
    if m:
        return float(m.group(1)), m.group(1)
    if LOW.search(s):
        return 0.0, '0'
    if HIGH.search(s):
        return 10.0, '10'
    return np.nan, 'UNREADABLE'


def to_num(df, kind):
    out = np.full(df.shape, np.nan)
    for j, c in enumerate(df.columns):
        s = df[c]
        v = pd.to_numeric(s, errors='coerce')
        words = s[v.isna() & s.notna()]
        if len(words):
            for w, n in words.value_counts().items():
                labels[kind][w] += int(n)
                if w not in reading:
                    reading[w] = read_label(w)
            v = v.where(v.notna(), s.map({w: reading[w][0] for w in words.unique()}))
        out[:, j] = v.to_numpy(float)
    out[(out < 0) | (out > 10)] = np.nan
    return out


def spread(x, w):
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    w = np.where(ok, w, 0.0)
    x0 = np.where(ok, x, 0.0)
    n = ok.sum(1)
    tot = w.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        w = w / tot[:, None]
        m = (w * x0).sum(1)
        s = np.sqrt((w * np.where(ok, x0 - m[:, None], 0.0) ** 2).sum(1))
    s[n < 2] = np.nan
    return s


acc = defaultdict(lambda: defaultdict(float))
seen = defaultdict(set)
rng = {}
cols = KEYS + SHARE + EXTRA + [f'{k}_{i}' for k in labels for i in range(1, K + 1)]
for ch in pd.read_csv(SRC, usecols=cols, dtype=str, encoding='latin1', chunksize=40000):
    ch = ch.reset_index(drop=True)
    sh = ch[SHARE].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    keys = list(map(tuple, ch[KEYS].fillna('').to_numpy()))
    codes, uniq = pd.factorize(pd.Series(keys))
    res = {}
    vals = {}
    for kind in labels:
        x = to_num(ch[[f'{kind}_{i}' for i in range(1, K + 1)]], kind)
        vals[kind] = x
        res[f'{kind.lower()}_unweighted'] = spread(x, np.ones_like(x))
        res[f'{kind.lower()}_weighted'] = spread(x, sh)
    for g, key in enumerate(uniq):
        i = np.where(codes == g)[0]
        a = acc[key]
        a['respondents'] += len(i)
        for name, v in res.items():
            z = v[i][np.isfinite(v[i])]
            a[name + '_sum'] += z.sum()
            a[name + '_n'] += len(z)
        for kind, x in vals.items():
            z = x[i]
            seen[key, kind].update(np.where(np.isfinite(z).any(0))[0].tolist())
            if np.isfinite(z).any():
                lo, hi = rng.get((key, kind), (np.inf, -np.inf))
                rng[key, kind] = (min(lo, np.nanmin(z)), max(hi, np.nanmax(z)))
        for e in EXTRA:
            a[e + '_n'] += ch[e].iloc[i].notna().sum()

rows = []
for key, a in acc.items():
    r = dict(zip(['country', 'iso2', 'year', 'studyid'], key), respondents=int(a['respondents']))
    for kind in labels:
        k = kind.lower()
        r[f'{k}_rated'] = len(seen[key, kind])
        r[f'{k}_min'], r[f'{k}_max'] = rng.get((key, kind), (np.nan, np.nan))
        for t in ('unweighted', 'weighted'):
            n = a[f'{k}_{t}_n']
            r[f'{k}_{t}'] = a[f'{k}_{t}_sum'] / n if n else np.nan
            r[f'{k}_{t}_n'] = int(n)
    for e in EXTRA:
        r[e.lower() + '_n'] = int(a[e + '_n'])
    rows.append(r)
d = pd.DataFrame(rows)
d['year'] = d['year'].astype(float).astype(int)
d = d.sort_values(['country', 'year', 'studyid'])
d.to_csv('wev_election_polarisation.csv', index=False)

L = [f"rows read: {d.respondents.sum()}   studies: {len(d)}   countries: {d.country.nunique()}"]
bad = 0
for kind, c in labels.items():
    L.append(f'\n{kind} ratings stored as words (count, read as):')
    for w, n in c.most_common():
        bad += n if reading[w][1] == 'UNREADABLE' else 0
        L.append(f'  {n:>8}  {w!r}  ->  {reading[w][1]}')
    if not c:
        L.append('  none')
L.append(f'\nUNREADABLE ratings: {bad}' + ('   <-- send this log before using the results' if bad else '   (good)'))
for kind in ('party', 'leader'):
    short = d[d[f'{kind}_min'].notna() & ((d[f'{kind}_min'] > 0) | (d[f'{kind}_max'] < 10))]
    L.append(f'{kind}: studies whose ratings do not span 0-10: {len(short)}')
    for r in short.itertuples():
        L.append(f"   {r.country} {r.year}: {getattr(r, kind + '_min')} to {getattr(r, kind + '_max')}")
m = d[d.year >= 2000]
L.append(f'\nSINCE 2000: {len(m)} studies')
for k in ('party', 'leader'):
    q = m[m[f'{k}_weighted'].notna()]
    L.append(f'  with {k} ratings: {len(q)} studies, {q.country.nunique()} countries, '
             f'{int((q.groupby("country").size() - 1).clip(lower=0).sum())} election-to-next-election pairs')
q = m[m.party_weighted.notna()]
for c, g in q.groupby('country'):
    L.append(f"    {c}: {', '.join(map(str, g.year))}")
for e in EXTRA:
    n = m[m[e.lower() + '_n'] > 0]
    L.append(f'  {e} asked in: {len(n)} studies, {n.country.nunique()} countries')
open('wev_build_log.txt', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
print('\nsaved wev_election_polarisation.csv and wev_build_log.txt')
