#!/usr/bin/env python3
"""Ways ML code breaks other than arithmetic: bad input, relations that must hold, odd CSVs, strided views, shuffles, size.
Usage: edge.py <build dir> [seed]. Every call runs in a forked child, so a crash is reported instead of ending the run."""
import ctypes as ct, math, os, pickle, sys, numpy as np
D = os.path.abspath(sys.argv[1]); SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1; r = np.random.default_rng(SEED)
lib = ct.CDLL(D + '/native.so'); lib.bp_run.restype = ct.c_uint32; CAP = 1 << 16; OUT = np.empty(CAP); nan, inf = math.nan, math.inf
ERR = dict(enumerate('? Empty Shape DimensionOverflow NonFinite IndexOutOfBounds BadOption CsvSyntax CsvRagged CsvCell Other'.split()))
def V(a): return ct.c_void_p(a.ctypes.data), ct.c_size_t(a.size)
def call(op, p1, p2, a, b, c):
    a, b, c = (np.array(x, dtype=np.float64).ravel() for x in (a, b, c))
    n = lib.bp_run(ct.c_uint32(op), ct.c_double(p1), ct.c_double(p2), *V(a), *V(b), *V(c), *V(OUT))
    return ERR[n - 0xFFFFFF00] if n >= 0xFFFFFF00 else OUT[:n].copy()
def many(cases):
    """results in order; a crashing case yields 'CRASH' and the rest carry on in a new child"""
    res = []
    while len(res) < len(cases):
        rd, wr = os.pipe(); pid = os.fork()
        if not pid:
            ct.CDLL(None).prctl(4, 0)          # PR_SET_DUMPABLE off: a crash here is a test result, not a system crash report
            os.close(rd); os.dup2(os.open('/dev/null', os.O_WRONLY), 2)
            with os.fdopen(wr, 'wb') as f:
                for c in cases[len(res):]: pickle.dump(call(*c), f); f.flush()
                os._exit(0)
        os.close(wr)
        with os.fdopen(rd, 'rb') as f:
            while True:
                try: res.append(pickle.load(f))
                except (EOFError, pickle.UnpicklingError): break
        if os.waitpid(pid, 0)[1] and len(res) < len(cases): res.append('CRASH')
    return res
bad = 0
def report(name, n, fails):
    global bad; bad += len(fails); print(f'{name:58} {n:7} checked {len(fails):5} wrong'); [print('    ', *(str(x)[:230] for x in f)) for f in fails[:4]]
def expect(name, items):
    """items: (label, case, expected) with expected 'error', a set of allowed error names, a list of values, or 'nocrash'"""
    res = many([c for _, c, _ in items]); f = []
    for (l, c, w), g in zip(items, res):
        s = isinstance(g, str)
        if w == 'nocrash': ok = g is not None and not (s and g == 'CRASH')
        elif w == 'error': ok = s and g != 'CRASH'
        elif isinstance(w, set): ok = s and g in w
        else: ok = not s and len(g) >= len(w) and all((math.isnan(x) and math.isnan(y)) or x == y or abs(x - y) <= 1e-12 * max(1, abs(y)) for x, y in zip(g, w))
        if not ok: f.append((l, '-> got', g if s else g[:6], '| expected', w))
    report(name, len(items), f)
def near(a, b, tol=1e-11): return not isinstance(a, str) and not isinstance(b, str) and len(a) == len(b) and np.array_equal(np.isnan(a), np.isnan(b)) and bool(np.all((a == b) | np.isnan(a) | (np.abs(a - b) <= tol * np.maximum(1, np.abs(b)))))

# 1. NaN / infinity / wrong lengths / empty in every argument of every function
n = 6; t = r.normal(size=n); y = np.array([0., 1, 0, 1, 1, 0]); w = np.ones(n); m3 = r.normal(size=(n, 3)); pr = np.full((n, 3), 1 / 3); y3 = np.array([0., 1, 2, 0, 1, 2])
base = {'stats': (0, 0, 0, t, [.5], []), 'regression': (1, 0, 0, t, t + .1, w), 'regression, no weights': (1, 0, 0, t, t + .1, []), 'multi-output': (2, 3, 0, m3, m3 + .1, w), 'ROC': (3, .5, 0, y, t, w), 'ROC, no weights': (3, .5, 0, y, t, []),
        'multiclass': (4, 3, 0, y3, pr, w), 'correlation': (5, 0, 0, t, t + y, []), 'column stats': (7, 3, 0, m3, [0], [])}
it = []
for k, c in base.items():
    for s in (3, 4, 5):
        x = np.array(c[s], float).ravel()
        if not x.size or (c[0] in (3, 4) and s == 3) or (c[0] == 7 and s == 4): continue
        for v in (nan, inf, -inf):
            for i in range(x.size): z = x.copy(); z[i] = v; d = list(c); d[s] = z; it.append((f'{k} arg{s - 2}[{i}]={v}', tuple(d), 'error'))
expect('NaN and infinity in any position give an error', it)
it = []
for k, c in base.items():
    for s in (3, 4, 5):
        x = np.array(c[s], float).ravel()
        if not x.size or c[0] in (0, 7): continue
        d = list(c); d[s] = x[:-1]; it.append((f'{k} arg{s - 2} one short', tuple(d), 'error')); d = list(c); d[s] = np.append(x, 1.); it.append((f'{k} arg{s - 2} one long', tuple(d), 'error'))
    e = list(c); e[3] = e[4] = e[5] = []; it.append((f'{k} empty', tuple(e), 'error'))
expect('wrong lengths and empty input give an error', it)
wb = [np.r_[-1., w[1:]], np.r_[-1e-300, w[1:]], 0 * w]; expect('negative or all-zero weights give an error', [(k, (*base[k][:5], q), 'error') for k in ('regression', 'multi-output', 'ROC', 'multiclass') for q in wb])
# 2. degenerate data
expect('degenerate data', [
    ('ROC single class', (3, .5, 0, np.ones(4), t[:4], []), 'error'), ('ROC three classes', (3, .5, 0, [0, 1, 2, 1], t[:4], []), 'error'),
    ('ROC zero weights remove one class', (3, .5, 0, [0, 0, 1, 1], t[:4], [1, 1, 0, 0]), 'error'), ('ROC all scores equal', (3, .5, 0, y, np.zeros(6), []), [.5, .5]),
    ('ROC -0.0 ties with 0.0', (3, 1, 0, [0, 1], [-0., 0.], []), [.5, .5]), ('ROC -0.0 ties with 0.0, weighted', (3, 1, 0, [0, 1], [0., -0.], [1, 1]), [.5, .5]), ('ROC huge labels', (3, 1, 0, [-2.**63, 2.**62], [0., 1.], []), [1., 1.]),
    *[(f'ROC max_fpr={v}', (3, v, 0, y, t, []), 'error') for v in (0, -1, 1.1, nan, inf)], ('ROC max_fpr=1e-300', (3, 1e-300, 0, y, t, []), 'nocrash'), ('ROC max_fpr=1e-12', (3, 1e-12, 0, [0, 1], [0., 1.], []), [1., 1.]),
    ('multiclass with only 2 classes present', (4, 3, 0, [0, 1, 0, 1, 1, 0], pr, []), 'error'), ('multiclass rows not summing to 1', (4, 3, 0, y3, 2 * pr, []), 'error'), ('multiclass zero weights remove a class', (4, 3, 0, y3, pr, [1, 1, 0, 1, 1, 0]), 'nocrash'),
    ('Pearson constant input', (5, 0, 0, np.ones(5), t[:5], []), 'error'), ('Pearson 1 row', (5, 0, 0, [1], [2], []), 'error'), ('Pearson 2 rows', (5, 0, 0, [1, 2], [5, 3], []), [-1., -1.]),
    ('Pearson constant 0.1', (5, 0, 0, np.full(9, .1), np.arange(9.), []), 'error'), ('R2 1 row', (1, 0, 0, [1], [2], []), 'error'),
    ('rank -0.0 ties with 0.0', (0, 0, 0, [-0., 0.], [0.], []), [0, 0, 0, 0, 0, 1, 1.5, 1.5]), ('variance ddof=n', (0, 3, 0, [1, 2, 3], [], []), 'error'), ('variance ddof=n+1', (0, 4, 0, [1, 2, 3], [], []), 'error'), ('variance ddof=2^63', (0, 2.**63, 0, [1, 2, 3], [], []), 'error'),
    *[(f'quantile q={v}', (0, 0, 0, t, [v], []), 'error') for v in (nan, -.1, 1.1, inf)], ('quantile of +-max float', (0, 0, 0, [-1.7e308, 1.7e308], [.5], []), 'nocrash'), ('quantile next to 1', (0, 0, 0, [1, 2, 3], [1 - 2**-53], []), 'nocrash'),
    *[(f'take_rows index {i}', (7, 3, 0, m3, [i], []), {'IndexOutOfBounds'}) for i in (6, 2.**63)],
])
g = [1., 1, 2, 2, 3, 3]
expect('splitters with bad options', [(f'{nm} k={k}', (o, kd, k, g, [7], []), 'error') for o in (6, 10) for kd, nm in ((0, 'KFold'), (1, 'Stratified'), (2, 'Group')) for k in ((0, 1, 7, 2.**33, 2.**63) if kd == 0 else (0, 1, 4, 7, 2.**33))]
    + [('LeaveOneGroupOut one group', (6, 3, 2, np.ones(5), [], []), 'error'), ('KFold empty', (6, 0, 2, [], [], []), 'error'), ('Stratified empty', (6, 1, 2, [], [], []), 'error'), ('Group empty', (6, 2, 2, [], [], []), 'error'), ('KFold k=n', (6, 0, 6, g, [], []), [6, 5, 1])])
# 3. relations that must hold whatever the right answer is
P = []; names = []
def rel(name, c1, c2, f=None): P.append((c1, c2)); names.append((name, f))
for _ in range(400):
    n = int(r.integers(6, 80)); t = r.normal(size=n) * 10**r.uniform(-3, 3) + r.choice([0, 1e6]); p = t + r.normal(size=n) * np.ptp(t) * .3; y = r.integers(0, 2, n).astype(float); y[:4] = 0, 1, 0, 1; s = np.round(r.normal(size=n), 1); w = r.integers(0, 4, n).astype(float); w[:4] = 1
    o = r.permutation(n); rep = np.repeat(np.arange(n), w.astype(int)); k = w > 0; junk = np.where(k, 0, r.choice([1e300, -1e300, 1e-300], n)); q = r.normal(size=n)
    rel('regression: row order does not matter', (1, 0, 0, t, p, w), (1, 0, 0, t[o], p[o], w[o])); rel('regression: weight 3 equals repeating the row 3 times', (1, 0, 0, t, p, w), (1, 0, 0, t[rep], p[rep], []))
    rel('regression: a zero-weight row has no effect, even at 1e300', (1, 0, 0, np.where(k, t, junk), np.where(k, p, -junk), w), (1, 0, 0, t[k], p[k], w[k])); rel('regression: doubling all weights changes nothing', (1, 0, 0, t, p, w), (1, 0, 0, t, p, w * 2))
    rel('ROC: row order does not matter', (3, .3, 0, y, s, w), (3, .3, 0, y[o], s[o], w[o])); rel('ROC: weight 3 equals repeating the row 3 times', (3, .3, 0, y, s, w), (3, .3, 0, y[rep], s[rep], []))
    rel('ROC: a zero-weight row has no effect', (3, .3, 0, y, np.where(k, s, junk), w), (3, .3, 0, y[k], s[k], w[k])); rel('ROC: swapping the classes gives 1 - AUC', (3, 1, 0, y, s, w), (3, 1, 0, 1 - y, s, w), lambda a, b: near(a[:1], 1 - b[:1]))
    rel('ROC: same AUC after an increasing transform of scores', (3, .3, 0, y, s, w), (3, .3, 0, y, np.exp(s * 5), w), lambda a, b: near(a[:2], b[:2])); rel('correlation: row order does not matter', (5, 0, 0, t, q, []), (5, 0, 0, t[o], q[o], []))
    rel('correlation: swapping x and y changes nothing', (5, 0, 0, t, q, []), (5, 0, 0, q, t, [])); rel('correlation: always within -1 and 1', (5, 0, 0, t, t * 3 + 1, []), (5, 0, 0, t, -t, []), lambda a, b: np.all(np.abs(a) <= 1) and np.all(np.abs(b) <= 1) and near(a, np.ones(2)) and near(b, -np.ones(2)))
res = many([c for p in P for c in p]); agg = {}
for i, (nm, f) in enumerate(names):
    a, b = res[2 * i], res[2 * i + 1]; ok = not isinstance(a, str) and not isinstance(b, str) and (f(a, b) if f else near(a, b)); e = agg.setdefault(nm, [0, []]); e[0] += 1
    if not ok: e[1].append(('got', a if isinstance(a, str) else a[:4], 'vs', b if isinstance(b, str) else b[:4], 'input', P[i][0][3][:4]))
for nm, (c, f) in agg.items(): report(nm, c, f)
# 4. shuffled splits: valid, balanced, repeatable, no group in two folds
cs = []; meta = []
for i in range(400):
    kd = i % 3; k = int(r.integers(2, 7)); n = int(r.integers(30, 200)); lab = r.integers(-9, 9, n).astype(float) if kd == 2 else r.choice([-1., 0, 5], n, p=[.2, .3, .5]); lab[:21] = np.repeat([-1., 0, 5], 7) if kd == 1 else lab[:21]
    if kd == 2: lab[:9] = np.arange(-9, 0)
    sd = int(r.integers(0, 2**40)); cs += [(10, kd, k, lab, [sd], []), (10, kd, k, lab, [sd], []), (10, kd, k, lab, [sd + 1], [])]; meta.append((kd, k, n, lab))
res = many(cs); f = []; differ = 0
for i, (kd, k, n, lab) in enumerate(meta):
    a, b, c = res[3 * i:3 * i + 3]
    if any(isinstance(x, str) for x in (a, b, c)): f.append((kd, k, a, b, c)); continue
    ok = len(a) == n and np.array_equal(a, b) and set(a) == set(range(k)); differ += not np.array_equal(a, c); cnt = np.bincount(a.astype(int), minlength=k)
    if kd == 0: ok &= np.ptp(cnt) <= 1
    if kd == 1: ok &= all(np.ptp(np.bincount(a[lab == v].astype(int), minlength=k)) <= 1 for v in set(lab))
    if kd == 2:
        ok &= all(len(set(a[lab == v])) == 1 for v in set(lab))
        ok &= np.ptp([len(set(lab[a == q])) for q in range(k)]) <= 1          # groups shared out evenly, like sklearn
    if not ok: f.append(('kind', kd, 'k', k, 'counts', cnt))
report('shuffled splits: complete, balanced, repeatable, no leaks', len(meta), f); report('shuffled splits: another seed gives another split', len(meta), [] if differ > .9 * len(meta) else [(differ,)])
# 5. views with gaps between columns must equal a compact copy, whatever is in the gaps
f = []; cs = []
for _ in range(300):
    n, k, gap = int(r.integers(2, 150)), int(r.integers(1, 10)), int(r.integers(1, 6)); A = r.normal(size=(n, k)); B = A + r.normal(size=(n, k)); w = r.uniform(.1, 2, n); pad = lambda M: np.hstack([M, r.choice([nan, inf, 1e300], (n, gap))]).ravel()[:n * (k + gap) - gap]
    cs += [(9, k, k + gap, pad(A), pad(B), w), (9, k, k, A, B, w)]
res = many(cs); report('views with gaps (NaN in the gaps) equal a compact copy', 300, [(a if isinstance(a, str) else a[:5], b if isinstance(b, str) else b[:5]) for a, b in zip(res[::2], res[1::2]) if not near(a, b)])
# 6. CSV
B = lambda s: list(s if isinstance(s, bytes) else s.encode()); ok = lambda rows, cols, *v: [cols, rows, cols, *v]
expect('CSV files', [(repr(s)[:60], (8, 0, 0, B(s), [], []), w) for s, w in [
    ('a,b\n1,2\n', ok(1, 2, 1, 2)), ('a,b\r\n1,2\r\n', ok(1, 2, 1, 2)), ('a,b\n1,2', ok(1, 2, 1, 2)), ('a,b\r1,2\r', ok(1, 2, 1, 2)), ('\ufeffa,b\n1,2\n', ok(1, 2, 1, 2)), (' a , b \n 1 ,\t2 \n', ok(1, 2, 1, 2)), ('a,b\n\n1,2\n\n', ok(1, 2, 1, 2)), ('a,b\n"1","2"\n', ok(1, 2, 1, 2)), ('"a,x",b\n1,2\n', ok(1, 2, 1, 2)), ('"a\nx",b\n1,2\n', ok(1, 2, 1, 2)), ('a,a\n1,2\n', ok(1, 2, 1, 2)),
    ('a\n1e3\n', ok(1, 1, 1000)), ('a\n-1E-3\n', ok(1, 1, -.001)), ('a\n+5\n', ok(1, 1, 5)), ('a\n.5\n', ok(1, 1, .5)), ('a\n5.\n', ok(1, 1, 5)), ('a\n0.1\n', ok(1, 1, .1)), ('a\n9007199254740993\n', ok(1, 1, 9007199254740992)), ('a\n5e-324\n', ok(1, 1, 5e-324)), ('a\n1.7976931348623157e308\n', ok(1, 1, 1.7976931348623157e308)), ('a\n' + '0' * 400 + '1\n', ok(1, 1, 1)), ('a\n0.' + '3' * 900 + '\n', ok(1, 1, 1 / 3)),
    ('', 'error'), ('\n', 'error'), ('a,b\n', 'error'), ('a,b\n1\n', 'error'), ('a,b\n1,2,3\n', 'error'), ('a,b\n1,2,\n', 'error'), ('a,b\n1,\n', 'error'), ('a\nabc\n', 'error'), ('a\n1 2\n', 'error'), ('a\n1_000\n', 'error'), ('a\n0x10\n', 'error'), ('a\n"1,5"\n', 'error'), ('a\nTrue\n', 'error'), ('a\n1\x002\n', 'error'), ('a\n\uff11\n', 'error'), ('a\n"1\n', 'error'), ('a\nnan\n', 'error'), ('a\nNA\n', 'error'), ('a\ninf\n', 'error'), ('a\n1e999\n', 'error'), (b'\xff\xfea\x00\n\x001\x00', 'error'), (b'a\n\xff\n', 'error')]])
al = [b'1', b'2.5', b'-', b'e', b'.', b',', b'\n', b'\r', b'"', b' ', b'\x00', b'\xff', b'nan', b'a', b'\xef\xbb\xbf', b'99999999999999999999']; cs = [(8, 0, 0, B(b''.join(al[i] for i in r.integers(0, len(al), r.integers(0, 40)))), [], []) for _ in range(20000)]
res = many(cs); report('CSV random garbage never crashes or yields NaN', len(cs), [(bytes(int(x) for x in c[3]), g if isinstance(g, str) else g[:6]) for c, g in zip(cs, res) if (isinstance(g, str) and g == 'CRASH') or (not isinstance(g, str) and not np.isfinite(g).all())])
# 7. size: 5 million rows against exact sums
n = 5_000_000; t = r.normal(size=n) + 1e6; e = r.normal(size=n) * .5; p = t + e; d = t - p; mu = math.fsum(t) / n; den = math.fsum((t - mu)**2); y = (r.random(n) < .5).astype(float)
g = many([(1, 0, 0, t, p, [])])[0]; want = [math.fsum(abs(d)) / n, math.fsum(d * d) / n, 1 - math.fsum(d * d) / den]; report('5 million rows: MAE, MSE, R2 within 1e-12', 3, [(g,)] if isinstance(g, str) else [(a, b) for a, b in zip(g, want) if abs(a - b) > 1e-12 * max(1, abs(b))])
g = many([(5, 0, 0, t, p, [])])[0]; q = p - math.fsum(p) / n; want = math.fsum((t - mu) * q) / math.sqrt(den * math.fsum(q * q)); report('5 million rows: Pearson within 1e-12', 1, [] if not isinstance(g, str) and abs(g[0] - want) < 1e-12 else [(g, want)])
print("seed", SEED, "total wrong", bad); sys.exit(bool(bad))
