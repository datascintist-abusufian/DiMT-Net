# Read only the needed columns from the V-Dem releases in the folder vintages, using little memory.
import bz2, gzip, lzma, struct, sys
import numpy as np, pandas as pd
KEEP = ['country_text_id', 'year', 'v2smonex', 'v2smcamp', 'v2smorgavgact', 'v2smgovdom', 'v2smpardom', 'v2smfordom', 'v2cacamps', 'v2smpolsoc', 'v2smpolhate']
SIZE = {10: 4, 13: 4, 14: 8}   # R logical, integer and real vectors

class Reader:
    def __init__(self, path, want):
        magic = open(path, 'rb').read(6)
        op = gzip.open if magic[:2] == b'\x1f\x8b' else bz2.open if magic[:2] == b'BZ' else lzma.open if magic == b'\xfd7zXZ\x00' else open
        self.f, self.want, self.refs, self.names, self.cols = op(path, 'rb'), want, [], None, {}
        assert self.f.read(5) in (b'RDX2\n', b'RDX3\n') and self.f.read(2) == b'X\n', 'unexpected file format'
        version = self.i(); self.i(); self.i()
        if version == 3: self.f.read(self.i())
        self.item(top=True)

    def i(self): return struct.unpack('>i', self.f.read(4))[0]

    def skip(self, n):
        while n > 0: n -= len(self.f.read(min(n, 1 << 20)))

    def vector(self, t, keep):
        n = self.i()
        if t == 16:
            out = []
            for _ in range(n):
                s = self.item()
                if keep: out.append(s)
            return out
        if not keep: self.skip(n * SIZE[t]); return None
        x = np.frombuffer(self.f.read(n * SIZE[t]), '>f8' if t == 14 else '>i4').astype(float)
        if t != 14: x[x == -2147483648] = np.nan
        return x

    def item(self, top=False, keep=True, frame=False):
        flags = self.i(); t = flags & 255; attr = flags & 512; tag = flags & 1024
        if t == 254 or 241 <= t <= 253 and t not in (247, 248, 249): return None
        if t == 255: return self.refs[(flags >> 8 or self.i()) - 1]
        if t == 1: s = self.item(); self.refs.append(s); return s
        if t == 9:
            n = self.i(); return None if n == -1 else self.f.read(n).decode('utf-8', 'replace')
        if t == 2:
            d = {}
            while t == 2:
                if attr: self.item()
                k = self.item() if tag else len(d)
                d[k] = self.item(frame=top); flags = self.i(); t = flags & 255; attr = flags & 512; tag = flags & 1024
            assert t == 254; return d
        if t == 238:
            info, state, _ = self.item(), self.item(), self.item(); cls = info[0]
            if cls == 'compact_intseq': return state[1] + state[2] * np.arange(state[0])
            return state[0]
        if t == 19:
            n = self.i(); v = []
            for j in range(n):
                x = self.item(keep=not frame or j in self.want)
                if frame and j in self.want: self.cols[j] = x
                elif not frame: v.append(x)
            a = self.item() if attr else {}
            if frame: self.names = a['names']; return None
            return v
        if t in (10, 13, 14, 16):
            x = self.vector(t, keep)
            if attr: self.item()
            return x
        raise ValueError(f'unsupported R type {t}')

if __name__ == '__main__':
    for v in (12, 13, 14, 15):
        path = f'vintages/V{v}.RData'
        names = Reader(path, set()).names                          # first pass: column names only
        at = {names.index(k): k for k in KEEP}
        r = Reader(path, set(at)); d = pd.DataFrame({k: r.cols[j] for j, k in at.items()})[KEEP]
        d = d[d.year >= 2000].reset_index(drop=True); d.to_pickle(f'vintages/v{v}.pkl')
        print(f'v{v}: {len(names)} columns in the file, {len(d)} rows kept, {d.country_text_id.nunique()} countries, {int(d.year.min())}-{int(d.year.max())}, missing values {int(d.isna().sum().sum())}', flush=True)
    print('done')
