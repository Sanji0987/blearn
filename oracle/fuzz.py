#!/usr/bin/env python3
"""Independent check of blearn's public API. Usage: fuzz.py <dir with native.so o3.wasm oz.wasm> [cases per group] [seed]

Expected values come from exact fractions where possible (mean, variance, MAE, MSE, R2, Pearson, ROC curve and AUC),
otherwise from sklearn/NumPy/SciPy. Output lengths are always checked. Both WASM builds must match native bit for bit."""
import ctypes as ct, math, random, subprocess, sys
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold

D = Path(sys.argv[1]).resolve(); N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
HERE = Path(__file__).resolve().parent
rng = random.Random(SEED); nr = np.random.default_rng(SEED); inf, nan = math.inf, math.nan
ct.CDLL(None).prctl(4, 0)  # PR_SET_DUMPABLE off: no system crash report if a broken build crashes
lib = ct.CDLL(str(D / 'native.so')); lib.bp_run.restype = ct.c_uint32
CAP = 1 << 16; OUT = np.empty(CAP)
def V(a): return ct.c_void_p(a.ctypes.data), ct.c_size_t(a.size)
def run(op, p1, p2, a, b, c):
    a, b, c = (np.array(x, dtype=np.float64).ravel() for x in (a, b, c))       # kept alive until the call returns
    n = lib.bp_run(ct.c_uint32(op), ct.c_double(p1), ct.c_double(p2), *V(a), *V(b), *V(c), *V(OUT))
    if n > CAP: n = 0                                                          # an error where a result was expected
    return np.concatenate([[op, p1, p2, a.size, b.size, c.size], a, b, c]), OUT[:n].copy()

def fp(x):
    if isinstance(x, float): return x
    try: return float(x)
    except OverflowError: return -inf if x < 0 else inf
def root(x):
    if not x: return 0.0
    with localcontext() as c:
        c.prec = 80; c.Emax = 10**6; c.Emin = -10**6
        return float((Decimal(x.numerator) / Decimal(x.denominator)).sqrt())
def same(g, w, rel=0.0, ab=0.0):
    """rel/ab tolerance; a result of 0 for a nonzero answer is only accepted through an explicit absolute tolerance"""
    if math.isnan(w): return math.isnan(g)
    if math.isinf(w) or not math.isfinite(g): return g == w
    if g == w: return True
    if g == 0 and w and not ab: return False
    return abs(g - w) <= max(rel * abs(w), ab, 5e-324 if rel else 0)
def reg(t, p, w):
    """exact (mae, mse, variance about the mean), weighted"""
    T = [(F(a), F(b), F(c)) for a, b, c in zip(t, p, w)]; W = sum(c for *_, c in T); m = sum(a * c for a, _, c in T) / W
    return sum(c * abs(a - b) for a, b, c in T) / W, sum(c * (a - b)**2 for a, b, c in T) / W, sum(c * (a - m)**2 for a, _, c in T) / W
def r2(c, ff): return 1 - c[1] / c[2] if c[2] else ((F(0) if c[1] else F(1)) if ff else (-inf if c[1] else nan))
def combine(cs, ff, vw):
    s = [r2(c, ff) for c in cs]; bad = [x for x in s if isinstance(x, float)]; tot = sum(c[2] for c in cs)
    if vw and tot: return nan if bad else sum(x * c[2] for x, c in zip(s, cs)) / tot
    if bad: return nan if any(map(math.isnan, bad)) else -inf
    return sum(s) / len(s)

checks = {}; wrong = {}; first = {}; blob = []; native = []
def record(name, ok, got, want, info=''):
    checks[name] = checks.get(name, 0) + 1
    if not ok:
        wrong[name] = wrong.get(name, 0) + 1; first.setdefault(name, (got, want, info))
def case(group, args, want):
    """want: list of (name, value, rel, abs)"""
    c, g = run(*args); blob.append(c); native.append(np.concatenate([[len(g)], g]))
    record(group + ' output length', len(g) == len(want), len(g), len(want), args[:3])
    if len(g) == len(want):
        for x, (nm, w, rel, ab) in zip(g, want): record(f'{group} {nm}', same(float(x), float(w), rel, ab), float(x), float(w), (args[0], args[1], args[2], *[np.ravel(z)[:4].tolist() for z in args[3:]]))

def values(n):
    k = rng.choice(['plain', 'ties', 'offset', 'tiny', 'huge', 'mixed', 'const', 'subnormal'])
    x = nr.normal(size=n)
    if k == 'ties': x = nr.integers(-3, 4, n).astype(float)
    if k == 'offset': x = x + rng.choice([-1, 1]) * 10**rng.uniform(3, 15)
    if k == 'tiny': x = x * 10**rng.uniform(-300, -50)
    if k == 'huge': x = x * 10**rng.uniform(50, 150)
    if k == 'mixed': x = x * 10**nr.uniform(-60, 60, n)
    if k == 'const': x = np.full(n, x[0])
    if k == 'subnormal': x = nr.integers(-9, 10, n) * 5e-324
    return k, x
def weights(n):
    k = rng.choice(['none', 'plain', 'zeros', 'wide', 'extreme'])
    if k == 'none': return np.empty(0)
    w = {'plain': nr.uniform(.1, 5, n), 'zeros': nr.uniform(.1, 5, n) * (nr.random(n) > .3), 'wide': 10**nr.uniform(-3, 3, n), 'extreme': 10**nr.uniform(-150, 150, n)}[k]
    if (w > 0).sum() < 2: w[:2] = 1.
    return w
size = lambda: rng.choice([2, 3, 4, 5, 7, 8, 9, 16, 31, 33, 65, 129, 130, 257])

for _ in range(N):                                                               # stats
    n = size(); k, x = values(n); dd = rng.choice([0, 1]); qs = [0., 1., .5, rng.random()]
    X = [F(v) for v in x]; m = sum(X) / n; var = sum((v - m)**2 for v in X) / (n - dd); s = float(np.max(np.abs(x)))
    want = [('mean', fp(m), 1e-12, 1e-14 * s), ('variance', fp(var), 1e-9, 0), ('std', root(var), 1e-9, 5e-324)]
    want += [('quantile', v, 1e-11, max(1e-13 * s, 5e-324)) for v in np.quantile(x, qs)]
    want += [('argsort', v, 0, 0) for v in np.argsort(x, kind='stable')] + [('rank', v, 0, 0) for v in rankdata(x)]
    case('stats', (0, dd, 0, x, qs, []), want)
for _ in range(N):                                                               # single-output regression
    n = size(); k, t = values(n); s = float(np.ptp(t)) or abs(float(t[0])) or 1.; w = weights(n)
    p = t + nr.normal(size=n) * s * rng.choice([0, 1e-8, .1, 1, 100])
    if rng.random() < .15: p = np.full(n, np.average(t, weights=w if w.size else None))
    if k == 'subnormal' and rng.random() < .5: p = np.zeros(n); w = np.empty(0)     # score near 0 with an unrepresentable mean
    c = reg(t, p, w if w.size else np.ones(n))
    case('regression ' + ('weighted' if w.size else 'unweighted'), (1, 0, 0, t, p, w), [('MAE', fp(c[0]), 1e-11, 0), ('MSE', fp(c[1]), 1e-10, 0)] + [('R2' + ('' if f else ' raw'), fp(r2(c, f)), 1e-9, 1e-9) for f in (1, 0)])
for _ in range(N):                                                               # multi-output regression
    n = rng.choice([2, 3, 5, 9, 33]); m = rng.choice([1, 2, 3, 5]); T = np.empty((n, m)); P = T.copy(); sc = rng.choice([2, 150])
    for j in range(m):
        s = 10**rng.uniform(-sc, sc); T[:, j] = nr.normal(size=n) * s
        if rng.random() < .15: T[:, j] = T[0, j]
        P[:, j] = T[:, j] + nr.normal(size=n) * s * rng.choice([0, .5]) if rng.random() < .85 else T[:, j].mean()
    w = weights(n); cs = [reg(T[:, j], P[:, j], w if w.size else np.ones(n)) for j in range(m)]
    want = [('MAE', fp(sum(c[0] for c in cs) / m), 1e-11, 0), ('MSE', fp(sum(c[1] for c in cs) / m), 1e-10, 0)]
    want += [('R2 ' + nm, fp(combine(cs, f, v)), 1e-9, 1e-9) for nm, f, v in [('uniform', 1, 0), ('variance-weighted', 1, 1), ('uniform raw', 0, 0), ('variance-weighted raw', 0, 1)]]
    want += [('MAE per output', fp(c[0]), 1e-11, 0) for c in cs] + [('MSE per output', fp(c[1]), 1e-10, 0) for c in cs]
    want += [('R2 per output', fp(r2(c, f)), 1e-9, 1e-9) for f in (1, 0) for c in cs]
    case('multi-output', (2, m, 0, T, P, w), want)
for _ in range(N):                                                               # ROC curve, AUC, partial AUC
    n = max(4, size()); lo = rng.randint(-50, 50); hi = lo + rng.randint(1, 50); y = nr.choice([lo, hi], n); y[:2] = lo, hi
    s = np.round(nr.uniform(-2, 2, n), 1) if rng.random() < .5 else nr.normal(size=n); w = weights(n)
    if w.size: w[:2] = np.where(w[:2] > 0, w[:2], 1.)
    W = [F(v) for v in w] if w.size else [F(1)] * n; tp = fpv = F(0); pts = [(F(0), F(0))]; th = [inf]; o = sorted((i for i in range(n) if W[i]), key=lambda i: -s[i])  # like sklearn, zero-weight rows add no point
    for q, i in enumerate(o):
        if y[i] == hi: tp += W[i]
        else: fpv += W[i]
        if q == len(o) - 1 or s[o[q + 1]] != s[i]: pts.append((fpv, tp)); th.append(float(s[i]))
    pts = [(a / fpv, b / tp) for a, b in pts]; area = lambda q: sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(q, q[1:]))
    mf = rng.choice([.1, .3, .8]); M = F(mf); cut = [q for q in pts if q[0] <= M]; rest = pts[len(cut):]
    if rest: a, b = cut[-1], rest[0]; cut = cut + [(M, a[1] + (M - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))]
    pa = F(1, 2) * (1 + (area(cut) - M * M / 2) / (M - M * M / 2))
    want = [('AUC', fp(area(pts)), 0, 1e-12), ('partial AUC', fp(pa), 0, 1e-10)] + [('curve fpr', fp(q[0]), 0, 1e-12) for q in pts] + [('curve tpr', fp(q[1]), 0, 1e-12) for q in pts] + [('curve threshold', v, 0, 0) for v in th]
    case('ROC', (3, mf, 0, y, s, w), want)
for _ in range(N // 5):                                                          # multiclass ROC AUC
    k = rng.randint(3, 5); n = rng.randint(4 * k, 80); cl = np.sort(nr.choice(np.arange(-30, 30), k, replace=False)); y = np.concatenate([cl, nr.choice(cl, n - k)]); nr.shuffle(y)
    s = np.exp(nr.normal(size=(n, k))); s /= s.sum(1, keepdims=True); w = nr.uniform(.1, 3, n) if rng.random() < .5 else np.empty(0); sw = w if w.size else None
    want = [('OvR ' + a, roc_auc_score(y, s, multi_class='ovr', average=a, sample_weight=sw), 0, 1e-11) for a in ('macro', 'weighted', 'micro')]
    if sw is None: want += [('OvO ' + a, roc_auc_score(y, s, multi_class='ovo', average=a), 0, 1e-11) for a in ('macro', 'weighted')]
    case('multiclass ROC', (4, k, 0, y, s, w), want)
for _ in range(N):                                                               # correlation
    n = max(3, size()); a = b = np.zeros(n)
    while np.ptp(a) == 0: a = values(n)[1]
    while np.ptp(b) == 0: b = values(n)[1] if rng.random() < .5 else a * rng.choice([-1, 1]) + nr.normal(size=n) * np.ptp(a)
    A = [F(v) for v in a]; B = [F(v) for v in b]; ma = sum(A) / n; mb = sum(B) / n
    cv = sum((x - ma) * (z - mb) for x, z in zip(A, B)); d = sum((x - ma)**2 for x in A) * sum((z - mb)**2 for z in B)
    case('correlation', (5, 0, 0, a, b, []), [('Pearson', math.copysign(root(cv * cv / d), cv) if cv else 0., 0, 1e-10), ('Spearman', spearmanr(a, b).statistic, 0, 1e-11)])
for i in range(N):                                                               # splitters: training AND validation indices
    kind = i % 4; n = rng.randint(10, 150)
    if kind == 0: k = rng.randint(2, 10); y = np.zeros(n); sp = KFold(k).split(np.zeros(n))
    elif kind == 1: k = rng.randint(2, 6); c = nr.choice(np.arange(-20, 20), rng.randint(2, 5), replace=False); y = np.concatenate([np.repeat(c, k), nr.choice(c, n)]); nr.shuffle(y); sp = StratifiedKFold(k).split(np.zeros(len(y)), y)
    else:
        g = nr.choice(np.arange(-50, 50), rng.randint(3, 18), replace=False); y = np.concatenate([g, nr.choice(g, n)]); nr.shuffle(y); k = rng.randint(2, min(8, len(g)))
        sp = GroupKFold(k).split(np.zeros(len(y)), groups=y) if kind == 2 else LeaveOneGroupOut().split(np.zeros(len(y)), groups=y)
    sp = list(sp); want = [('fold count', len(sp), 0, 0)]
    for tr, te in sp: want += [('fold size', len(tr), 0, 0), ('fold size', len(te), 0, 0)] + [('train index', v, 0, 0) for v in tr] + [('validation index', v, 0, 0) for v in te]
    case(['KFold', 'StratifiedKFold', 'GroupKFold', 'LeaveOneGroupOut'][kind], (6, kind, k, y, [], []), want)
for _ in range(N // 3):                                                          # matrix ops and column stats
    n = rng.choice([2, 3, 8, 33, 130]); m = rng.choice([1, 2, 3, 4, 5, 8, 9, 40]); X = np.column_stack([values(n)[1] for _ in range(m)]); dd = rng.choice([0, 1]); idx = nr.integers(0, n, rng.randint(1, 2 * n))
    mu = []; va = []; sc = np.abs(X).max(0)
    for j in range(m): c = [F(v) for v in X[:, j]]; q = sum(c) / n; mu.append(fp(q)); va.append(fp(sum((v - q)**2 for v in c) / (n - dd)))
    want = [('column mean', v, 1e-12, 1e-14 * s) for _ in 'ab' for v, s in zip(mu, sc)] + [('column variance', v, 1e-9, 0) for v in va] + [('transpose', v, 0, 0) for v in X.T.ravel()] + [('take_rows', v, 0, 0) for v in X[idx].ravel()]
    case('matrix', (7, m, dd, X, idx, []), want)
for _ in range(N // 3):                                                          # CSV
    n = rng.randint(1, 30); m = rng.randint(1, 8); X = np.column_stack([values(n)[1] for _ in range(m)]); nl = rng.choice(['\n', '\r\n']); q = rng.random() < .4
    cell = lambda v: rng.choice(['"%s"', '%s']) % repr(float(v)) if q else repr(float(v))
    txt = ','.join(f'c{j}' for j in range(m)) + nl + nl.join(','.join(map(cell, r)) for r in X) + rng.choice(['', nl])
    case('CSV', (8, 0, 0, list(txt.encode()), [], []), [('shape', m, 0, 0), ('shape', n, 0, 0), ('shape', m, 0, 0)] + [('value', v, 0, 0) for v in X.ravel()])

np.concatenate(blob).tofile(D / 'cases.bin'); nat = np.concatenate(native)
print(f'seed {SEED}: {len(blob)} cases, {sum(checks.values())} values checked, {sum(wrong.values())} wrong')
for k in checks: print(f'  {k:42} {checks[k]:8} checked {wrong.get(k, 0):6} wrong')
for k, v in first.items(): print(f'  FIRST {k}: got {v[0]!r} want {v[1]!r} input {v[2]}')
bad = bool(wrong)
for l in ('o3', 'oz'):
    if not (D / f'{l}.wasm').exists(): print(f'  WASM {l}: MISSING'); bad = True; continue
    subprocess.run(['node', str(HERE / 'run_wasm.mjs'), str(D / f'{l}.wasm'), str(D / 'cases.bin'), str(D / f'{l}.bin')], check=True)
    w = np.fromfile(D / f'{l}.bin'); eq = len(w) == len(nat)
    diff = int((~((w == nat) & (np.signbit(w) == np.signbit(nat)) | (np.isnan(w) & np.isnan(nat)))).sum()) if eq else -1
    print(f'  WASM {l}: {len(w)} values, native {len(nat)}, differing {diff}'); bad |= diff != 0
sys.exit(bad)
