#!/usr/bin/env python3
"""Ways ML code breaks other than arithmetic: bad input, exact error fields, relations that must hold, odd CSVs, strided views, shuffles, size.
Usage: edge.py <build dir> [seed]. Every call runs in a forked child with a hard time limit so crashes and hangs are reported without leaving any process behind."""
import ctypes as ct, math, os, pickle, select, signal, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

D = os.path.abspath(sys.argv[1]); SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1; r = np.random.default_rng(SEED)
HERE = Path(__file__).resolve().parent
lib = ct.CDLL(D + '/native.so'); lib.bp_run.restype = ct.c_uint32; CAP = 1 << 16; OUT = np.empty(CAP); nan, inf = math.nan, math.inf
ERR = {
    1: 'Empty', 2: 'Shape', 3: 'DimensionOverflow', 4: 'NonFinite', 5: 'IndexOutOfBounds',
    6: 'BadOption', 7: 'Singular', 8: 'NotConverged', 9: 'CsvSyntax', 10: 'CsvRagged', 11: 'CsvCell',
}
ERR_CODE = {v: k for k, v in ERR.items()}


def err(name: str, *fields: int):
    return ('ERR', name, tuple(int(x) for x in fields))


def is_err(x):
    return isinstance(x, tuple) and len(x) == 3 and x[0] == 'ERR'


def V(a): return ct.c_void_p(a.ctypes.data), ct.c_size_t(a.size)


def call(op, p1, p2, a, b, c):
    a, b, c = (np.array(x, dtype=np.float64).ravel() for x in (a, b, c))
    n = lib.bp_run(ct.c_uint32(op), ct.c_double(p1), ct.c_double(p2), *V(a), *V(b), *V(c), *V(OUT))
    if n >= 0xFFFFFF00:
        code = int(n - 0xFFFFFF00)
        nf = int(OUT[0])
        return ('ERR', ERR.get(code, f'Unknown({code})'), tuple(int(x) for x in OUT[1:1 + nf]))
    return OUT[:n].copy()


def write_all(fd: int, data: bytes):
    mv = memoryview(data)
    off = 0
    while off < len(data):
        off += os.write(fd, mv[off:])


def recv_exact(fd: int, n: int, deadline: float):
    buf = bytearray()
    while len(buf) < n:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return None
        rlist, _, _ = select.select([fd], [], [], rem)
        if not rlist:
            return None
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            return b''
        buf.extend(chunk)
    return bytes(buf)


def many(cases, timeout=3.0, max_hangs_per_op=2):
    """Results in order; crashing calls yield 'CRASH' and hanging calls are killed, reaped, and yield 'HANG'."""
    res = [None] * len(cases)
    hangs_by_op = {}
    idx = 0
    while idx < len(cases):
        if hangs_by_op.get(cases[idx][0], 0) >= max_hangs_per_op:
            res[idx] = 'HANG'
            idx += 1
            continue
        batch = []
        j = idx
        while j < len(cases):
            if res[j] is None and hangs_by_op.get(cases[j][0], 0) < max_hangs_per_op:
                batch.append(j)
            j += 1
        rd, wr = os.pipe(); pid = os.fork()
        if not pid:
            os.setpgrp()
            ct.CDLL(None).prctl(4, 0)          # PR_SET_DUMPABLE off
            os.close(rd); os.dup2(os.open('/dev/null', os.O_WRONLY), 2)
            for pos in batch:
                payload = pickle.dumps(call(*cases[pos]), protocol=pickle.HIGHEST_PROTOCOL)
                write_all(wr, struct.pack('<I', len(payload)) + payload)
            os.close(wr)
            os._exit(0)
        os.close(wr)
        killed = False
        done = 0
        while done < len(batch):
            pos = batch[done]
            deadline = time.monotonic() + timeout
            hdr = recv_exact(rd, 4, deadline)
            if hdr is None:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                killed = True
                op = cases[pos][0]
                hangs_by_op[op] = hangs_by_op.get(op, 0) + 1
                res[pos] = 'HANG'
                done += 1
                break
            if hdr == b'':
                break
            sz = struct.unpack('<I', hdr)[0]
            body = recv_exact(rd, sz, deadline)
            if body is None:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                killed = True
                op = cases[pos][0]
                hangs_by_op[op] = hangs_by_op.get(op, 0) + 1
                res[pos] = 'HANG'
                done += 1
                break
            if body == b'':
                break
            res[pos] = pickle.loads(body)
            done += 1
        os.close(rd)
        if not killed:
            _, status = os.waitpid(pid, 0)
            if status != 0 and done < len(batch):
                res[batch[done]] = 'CRASH'
                done += 1
        while idx < len(cases) and res[idx] is not None:
            idx += 1
    return res


def encode_case(op, p1, p2, a, b, c):
    a, b, c = (np.array(x, dtype=np.float64).ravel() for x in (a, b, c))
    return np.concatenate([[op, p1, p2, a.size, b.size, c.size], a, b, c])


def encode_res(g):
    if is_err(g):
        code = ERR_CODE[g[1]]
        fields = g[2]
        return np.array([-float(code), float(len(fields)), *(float(x) for x in fields)], dtype=np.float64)
    return np.concatenate([[float(len(g))], g])


bad = 0
wasm_blob = []
wasm_nat = []


def report(name, n, fails):
    global bad; bad += len(fails); print(f'{name:58} {n:7} checked {len(fails):5} wrong'); [print('    ', *(str(x)[:230] for x in f)) for f in fails[:4]]


def expect(name, items, compare_wasm=True):
    """items: (label, case, expected) with expected err(name, *fields), a set of err(...), a list of values, or 'nocrash'."""
    res = many([c for _, c, _ in items]); f = []
    for (l, c, w), g in zip(items, res):
        s = isinstance(g, str)
        e = is_err(g)
        if compare_wasm and not s:
            wasm_blob.append(encode_case(*c))
            wasm_nat.append(encode_res(g))
        if s:
            ok = False  # 'CRASH' and 'HANG' always fail
        elif w == 'nocrash':
            ok = g is not None
        elif is_err(w):
            ok = e and g == w
        elif isinstance(w, set):
            ok = e and g in w
        else:
            ok = not e and len(g) >= len(w) and all((math.isnan(x) and math.isnan(y)) or x == y or abs(x - y) <= 1e-12 * max(1, abs(y)) for x, y in zip(g, w))
        if not ok:
            f.append((l, '-> got', g if (s or e) else g[:6], '| expected', w))
    report(name, len(items), f)


def near(a, b, tol=1e-11):
    return (
        not isinstance(a, str) and not isinstance(b, str)
        and not is_err(a) and not is_err(b)
        and len(a) == len(b)
        and np.array_equal(np.isnan(a), np.isnan(b))
        and bool(np.all((a == b) | np.isnan(a) | (np.abs(a - b) <= tol * np.maximum(1, np.abs(b)))))
    )


# 1. NaN / infinity / wrong lengths / empty in every argument of every function — checking exact error variants & fields
n = 6; t = r.normal(size=n); y = np.array([0., 1, 0, 1, 1, 0]); w = np.ones(n); m3 = r.normal(size=(n, 3)); pr = np.full((n, 3), 1 / 3); y3 = np.array([0., 1, 2, 0, 1, 2])
base = {'stats': (0, 0, 0, t, [.5], []), 'regression': (1, 0, 0, t, t + .1, w), 'regression, no weights': (1, 0, 0, t, t + .1, []), 'multi-output': (2, 3, 0, m3, m3 + .1, w), 'ROC': (3, .5, 0, y, t, w), 'ROC, no weights': (3, .5, 0, y, t, []),
        'multiclass': (4, 3, 0, y3, pr, w), 'correlation': (5, 0, 0, t, t + y, []), 'column stats': (7, 3, 0, m3, [0], []),
        'viz histogram': (11, 4, 0, t, [], []), 'viz boxplot': (12, 0, 0, t, [], [])}
it = []
for k, c in base.items():
    for s in (3, 4, 5):
        x = np.array(c[s], float).ravel()
        if not x.size or (c[0] in (3, 4) and s == 3) or (c[0] == 7 and s == 4): continue
        for v in (nan, inf, -inf):
            for i in range(x.size):
                z = x.copy(); z[i] = v; d = list(c); d[s] = z
                want_e = err('BadOption') if (c[0] == 0 and s == 4) else err('NonFinite', i)
                it.append((f'{k} arg{s - 2}[{i}]={v}', tuple(d), want_e))
expect('NaN and infinity give exact NonFinite{index} / BadOption', it)

it = []
for k, c in base.items():
    for s in (3, 4, 5):
        x = np.array(c[s], float).ravel()
        if not x.size or c[0] in (0, 7, 11, 12): continue
        for delta, tag in ((-1, 'one short'), (1, 'one long')):
            d = list(c)
            d[s] = x[:-1] if delta < 0 else np.append(x, 1.)
            new_len = len(d[s])
            if c[0] == 2:
                # multi-output MatView.from_slice(a.len() // 3, 3, ...)
                if s == 3: want_e = err('Shape', (new_len // 3) * 3, new_len)
                elif s == 4: want_e = err('Shape', len(x), new_len)
                else: want_e = err('Shape', n, new_len)
            elif c[0] == 4:
                if s == 3: want_e = err('Shape', new_len * 3, n * 3)
                elif s == 4: want_e = err('Shape', n * 3, new_len)
                else: want_e = err('Shape', n, new_len)
            else:
                if s == 3: want_e = err('Shape', new_len, len(x))
                else: want_e = err('Shape', n, new_len)
            it.append((f'{k} arg{s - 2} {tag}', tuple(d), want_e))
    e = list(c); e[3] = e[4] = e[5] = []
    empty_want = err('BadOption') if c[0] in (3, 5) else err('Empty')
    it.append((f'{k} empty', tuple(e), empty_want))
expect('wrong lengths and empty input give exact Shape/Empty', it)

wb = [np.r_[-1., w[1:]], np.r_[-1e-300, w[1:]], 0 * w]
expect('negative or all-zero weights give exact BadOption', [(k, (*base[k][:5], q), err('BadOption')) for k in ('regression', 'multi-output', 'ROC', 'multiclass') for q in wb])

# 2. degenerate data with exact error variants & fields
expect('degenerate data', [
    ('ROC single class', (3, .5, 0, np.ones(4), t[:4], []), err('BadOption')),
    ('ROC three classes', (3, .5, 0, [0, 1, 2, 1], t[:4], []), err('BadOption')),
    ('ROC zero weights remove one class', (3, .5, 0, [0, 0, 1, 1], t[:4], [1, 1, 0, 0]), err('BadOption')),
    ('ROC all scores equal', (3, .5, 0, y, np.zeros(6), []), [.5, .5]),
    ('ROC -0.0 ties with 0.0', (3, 1, 0, [0, 1], [-0., 0.], []), [.5, .5]),
    ('ROC -0.0 ties with 0.0, weighted', (3, 1, 0, [0, 1], [0., -0.], [1, 1]), [.5, .5]),
    ('ROC huge labels', (3, 1, 0, [-2.**63, 2.**62], [0., 1.], []), [1., 1.]),
    *[(f'ROC max_fpr={v}', (3, v, 0, y, t, []), err('BadOption')) for v in (0, -1, 1.1, nan, inf)],
    ('ROC max_fpr=1e-300', (3, 1e-300, 0, y, t, []), 'nocrash'),
    ('ROC max_fpr=1e-12', (3, 1e-12, 0, [0, 1], [0., 1.], []), [1., 1.]),
    ('multiclass with only 2 classes present', (4, 3, 0, [0, 1, 0, 1, 1, 0], pr, []), err('Shape', 2, 3)),
    ('multiclass rows not summing to 1', (4, 3, 0, y3, 2 * pr, []), err('BadOption')),
    ('multiclass zero weights remove a class', (4, 3, 0, y3, pr, [1, 1, 0, 1, 1, 0]), 'nocrash'),
    ('Pearson constant input', (5, 0, 0, np.ones(5), t[:5], []), err('BadOption')),
    ('Pearson 1 row', (5, 0, 0, [1], [2], []), err('BadOption')),
    ('Pearson 2 rows', (5, 0, 0, [1, 2], [5, 3], []), [-1., -1.]),
    ('Pearson constant 0.1', (5, 0, 0, np.full(9, .1), np.arange(9.), []), err('BadOption')),
    ('R2 1 row', (1, 0, 0, [1], [2], []), err('BadOption')),
    ('rank -0.0 ties with 0.0', (0, 0, 0, [-0., 0.], [0.], []), [0, 0, 0, 0, 0, 1, 1.5, 1.5]),
    ('variance ddof=n', (0, 3, 0, [1, 2, 3], [], []), err('BadOption')),
    ('variance ddof=n+1', (0, 4, 0, [1, 2, 3], [], []), err('BadOption')),
    ('variance ddof=2^63', (0, 2.**63, 0, [1, 2, 3], [], []), err('BadOption')),
    *[(f'quantile q={v}', (0, 0, 0, t, [v], []), err('BadOption')) for v in (nan, -.1, 1.1, inf)],
    ('quantile of +-max float', (0, 0, 0, [-1.7e308, 1.7e308], [.5], []), 'nocrash'),
    ('quantile next to 1', (0, 0, 0, [1, 2, 3], [1 - 2**-53], []), 'nocrash'),
    ('take_rows index 6', (7, 3, 0, m3, [6], []), err('IndexOutOfBounds', 6, 6)),
    ('take_rows index 2^63', (7, 3, 0, m3, [2.**63], []), err('IndexOutOfBounds', 2**63, 6)),
    # blearn.viz histogram, boxplot, and cv_fold_summary edge cases
    ('histogram exact edges + last bin inclusive', (11, 4, 0, [0., 1., 2., 3., 4.], [], []), [4, 1, 1, 1, 2, 0., 1., 2., 3., 4.]),
    ('histogram constant even bins', (11, 4, 0, [5., 5., 5.], [], []), [4, 0, 0, 3, 0, 4.5, 4.75, 5.0, 5.25, 5.5]),
    ('histogram constant odd bins', (11, 5, 0, [5., 5., 5.], [], []), [5, 0, 0, 3, 0, 0, 4.5, 4.7, 4.9, 5.1, 5.3, 5.5]),
    ('histogram constant -0.0/0.0', (11, 3, 0, [-0., 0.], [], []), [3, 0, 2, 0, -0.5, -0.5 + 1.0 / 3.0, -0.5 + 2.0 / 3.0, 0.5]),
    ('histogram single bin', (11, 1, 0, [-10., 0., 20.], [], []), [1, 3, -10., 20.]),
    ('histogram subnormal step==0', (11, 2, 0, [-5e-324, 5e-324], [], []), [2, 1, 1, -5e-324, 0.0, 5e-324]),
    ('histogram 1e300 finite range', (11, 4, 0, [-1e300, 1e300], [], []), [4, 1, 0, 0, 1, -1e300, -5e299, 0.0, 5e299, 1e300]),
    ('histogram n_bins=0', (11, 0, 0, [1., 2.], [], []), err('BadOption')),
    ('histogram n_bins=65537', (11, 65537, 0, [1., 2.], [], []), err('BadOption')),
    ('histogram constant 1e20 unresolvable', (11, 4, 0, [1e20, 1e20], [], []), err('BadOption')),
    ('histogram [-1e308, 1e308] delta overflow', (11, 4, 0, [-1e308, 1e308], [], []), err('BadOption')),
    ('histogram subnormal too many bins', (11, 5, 0, [-5e-324, 5e-324], [], []), err('BadOption')),
    ('boxplot constant', (12, 0, 0, [3., 3., 3., 3.], [], []), [3., 3., 3., 3., 3., 0., 3., 3., 0]),
    ('boxplot single element', (12, 0, 0, [7.5], [], []), [7.5, 7.5, 7.5, 7.5, 7.5, 0., 7.5, 7.5, 0]),
    ('boxplot clamped whisker', (12, 0, 0, [-100., 1., 1., 1.], [], []), [-100., -24.25, 1., 1., 1., 25.25, -24.25, 1., 1, 0]),
    ('boxplot extreme 1e308 outlier', (12, 0, 0, [-1.7e308, 0.4e308, 1.0e308, 1.7e308, 1.7e308], [], []), [-1.7e308, 0.4e308, 1.0e308, 1.7e308, 1.7e308, 1.3e308, 0.4e308, 1.7e308, 1, 0]),
    ('cv_summary empty', (13, 2, 0, [], [], []), err('Empty')),
    ('cv_summary n_splits=1', (13, 1, 0, [0, 0], [], []), err('BadOption')),
    ('cv_summary n_splits>n', (13, 3, 0, [0, 1], [], []), err('BadOption')),
    ('cv_summary fold out of bounds', (13, 2, 0, [0, 2, 1], [], []), err('IndexOutOfBounds', 2, 2)),
    ('cv_summary labels shape mismatch', (13, 2, 1, [0, 1, 0, 1], [1, 2], []), err('Shape', 4, 2)),
    ('cv_summary groups shape mismatch', (13, 2, 2, [0, 1, 0, 1], [], [10, 20, 30]), err('Shape', 4, 3)),
])
g = [1., 1, 2, 2, 3, 3]
expect('splitters with bad options', [(f'{nm} k={k}', (o, kd, k, g, [7], []), err('BadOption')) for o in (6, 10) for kd, nm in ((0, 'KFold'), (1, 'Stratified'), (2, 'Group')) for k in ((0, 1, 7, 2.**33, 2.**63) if kd == 0 else (0, 1, 4, 7, 2.**33))]
    + [('LeaveOneGroupOut one group', (6, 3, 2, np.ones(5), [], []), err('BadOption')), ('KFold empty', (6, 0, 2, [], [], []), err('BadOption')), ('Stratified empty', (6, 1, 2, [], [], []), err('BadOption')), ('Group empty', (6, 2, 2, [], [], []), err('BadOption')), ('KFold k=n', (6, 0, 6, g, [], []), [6, 5, 1])])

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
    rel('histogram: row order does not matter', (11, 10, 0, t, [], []), (11, 10, 0, t[o], [], []))
    rel('boxplot: row order does not change summary or outlier count', (12, 0, 0, t, [], []), (12, 0, 0, t[o], [], []), lambda a, b: near(a[:9], b[:9]))
res = many([c for p in P for c in p]); agg = {}
for i, (nm, f) in enumerate(names):
    a, b = res[2 * i], res[2 * i + 1]; ok = not isinstance(a, str) and not isinstance(b, str) and not is_err(a) and not is_err(b) and (f(a, b) if f else near(a, b)); e = agg.setdefault(nm, [0, []]); e[0] += 1
    if not ok: e[1].append(('got', a if (isinstance(a, str) or is_err(a)) else a[:4], 'vs', b if (isinstance(b, str) or is_err(b)) else b[:4], 'input', P[i][0][3][:4]))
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
    if any(isinstance(x, str) or is_err(x) for x in (a, b, c)): f.append((kd, k, a, b, c)); continue
    ok = len(a) == n and np.array_equal(a, b) and set(a) == set(range(k)); differ += not np.array_equal(a, c); cnt = np.bincount(a.astype(int), minlength=k)
    if kd == 0: ok &= np.ptp(cnt) <= 1
    if kd == 1: ok &= all(np.ptp(np.bincount(a[lab == v].astype(int), minlength=k)) <= 1 for v in set(lab))
    if kd == 2:
        ok &= all(len(set(a[lab == v])) == 1 for v in set(lab))
        ok &= np.ptp([len(set(lab[a == q])) for q in range(k)]) <= 1
    if not ok: f.append(('kind', kd, 'k', k, 'counts', cnt))
report('shuffled splits: complete, balanced, repeatable, no leaks', len(meta), f); report('shuffled splits: another seed gives another split', len(meta), [] if differ > .9 * len(meta) else [(differ,)])

# 5. views with gaps between columns must equal a compact copy, whatever is in the gaps
cs = []
for _ in range(300):
    n, k, gap = int(r.integers(2, 150)), int(r.integers(1, 10)), int(r.integers(1, 6)); A = r.normal(size=(n, k)); B = A + r.normal(size=(n, k)); w = r.uniform(.1, 2, n); pad = lambda M: np.hstack([M, r.choice([nan, inf, 1e300], (n, gap))]).ravel()[:n * (k + gap) - gap]
    cs += [(9, k, k + gap, pad(A), pad(B), w), (9, k, k, A, B, w)]
res = many(cs); report('views with gaps (NaN in the gaps) equal a compact copy', 300, [(a if (isinstance(a, str) or is_err(a)) else a[:5], b if (isinstance(b, str) or is_err(b)) else b[:5]) for a, b in zip(res[::2], res[1::2]) if not near(a, b)])

# 6. CSV with exact error variants and fields (line, col, expected_cols, actual_cols, byte_offset, index)
B = lambda s: list(s if isinstance(s, bytes) else s.encode()); ok = lambda rows, cols, *v: [cols, rows, cols, *v]
expect('CSV files (values and exact error fields)', [(repr(s)[:60], (8, 0, 0, B(s), [], []), w) for s, w in [
    ('a,b\n1,2\n', ok(1, 2, 1, 2)), ('a,b\r\n1,2\r\n', ok(1, 2, 1, 2)), ('a,b\n1,2', ok(1, 2, 1, 2)), ('a,b\r1,2\r', ok(1, 2, 1, 2)), ('\ufeffa,b\n1,2\n', ok(1, 2, 1, 2)), (' a , b \n 1 ,\t2 \n', ok(1, 2, 1, 2)), ('a,b\n\n1,2\n\n', ok(1, 2, 1, 2)), ('a,b\n"1","2"\n', ok(1, 2, 1, 2)), ('"a,x",b\n1,2\n', ok(1, 2, 1, 2)), ('"a\nx",b\n1,2\n', ok(1, 2, 1, 2)), ('a,a\n1,2\n', ok(1, 2, 1, 2)),
    ('a\n1e3\n', ok(1, 1, 1000)), ('a\n-1E-3\n', ok(1, 1, -.001)), ('a\n+5\n', ok(1, 1, 5)), ('a\n.5\n', ok(1, 1, .5)), ('a\n5.\n', ok(1, 1, 5)), ('a\n0.1\n', ok(1, 1, .1)), ('a\n9007199254740993\n', ok(1, 1, 9007199254740992)), ('a\n5e-324\n', ok(1, 1, 5e-324)), ('a\n1.7976931348623157e308\n', ok(1, 1, 1.7976931348623157e308)), ('a\n' + '0' * 400 + '1\n', ok(1, 1, 1)), ('a\n0.' + '3' * 900 + '\n', ok(1, 1, 1 / 3)),
    ('', err('Empty')), ('\n', err('Empty')), ('a,b\n', err('Empty')),
    ('a,b\n1\n', err('CsvRagged', 2, 2, 1)), ('a,b\n1,2,3\n', err('CsvRagged', 2, 2, 3)), ('a,b\n1,2,\n', err('CsvRagged', 2, 2, 3)),
    ('a,b\n1,\n', err('CsvCell', 2, 1)), ('a,b,c\n1,2,3\n4,5,bad\n', err('CsvCell', 3, 2)),
    ('a\nabc\n', err('CsvCell', 2, 0)), ('a\n1 2\n', err('CsvCell', 2, 0)), ('a\n1_000\n', err('CsvCell', 2, 0)), ('a\n0x10\n', err('CsvCell', 2, 0)),
    ('a\n"1,5"\n', err('CsvCell', 2, 0)), ('a\nTrue\n', err('CsvCell', 2, 0)), ('a\n1\x002\n', err('CsvCell', 2, 0)), ('a\n\uff11\n', err('CsvCell', 2, 0)),
    ('a\n"1\n', err('CsvSyntax', 2, 3)),
    ('a\n"1"x\n', err('CsvSyntax', 2, 6)),
    ('a,b\n1,"2"x\n', err('CsvSyntax', 2, 10)),
    ('a\n1"2\n', err('CsvSyntax', 2, 4)),
    ('"a"b\n1\n', err('CsvSyntax', 1, 4)),
    ('a\nnan\n', err('NonFinite', 0)), ('a\nNA\n', err('CsvCell', 2, 0)), ('a\ninf\n', err('NonFinite', 0)), ('a\n1e999\n', err('NonFinite', 0)),
    ('a,b\n1,2\n3,nan\n', err('NonFinite', 3)),
    (b'\xff\xfea\x00\n\x001\x00', err('CsvCell', 1, 0)), (b'a\n\xff\n', err('CsvCell', 2, 0)),
]])

al = [b'1', b'2.5', b'-', b'e', b'.', b',', b'\n', b'\r', b'"', b' ', b'\x00', b'\xff', b'nan', b'a', b'\xef\xbb\xbf', b'99999999999999999999']
cs = [(8, 0, 0, B(b''.join(al[i] for i in r.integers(0, len(al), r.integers(0, 40)))), [], []) for _ in range(20000)]
res = many(cs)
report('CSV random garbage never crashes, hangs, or yields NaN', len(cs), [
    (bytes(int(x) for x in c[3]), g if (isinstance(g, str) or is_err(g)) else g[:6])
    for c, g in zip(cs, res)
    if (isinstance(g, str) and g in ('CRASH', 'HANG')) or (not isinstance(g, str) and not is_err(g) and not np.isfinite(g).all())
])

# 7. Compare WASM (o3 and oz) against native on all error-detail, degenerate, and CSV edge cases
if wasm_blob:
    cases_path = Path(D) / 'edge_cases.bin'
    np.concatenate(wasm_blob).tofile(cases_path)
    nat_arr = np.concatenate(wasm_nat)
    for l in ('o3', 'oz'):
        wpath = Path(D) / f'{l}.wasm'
        outp = Path(D) / f'edge_{l}.bin'
        if not wpath.exists():
            report(f'WASM {l} error details match native', 1, [('MISSING', str(wpath))])
            continue
        proc = subprocess.Popen(
            ['node', str(HERE / 'run_wasm.mjs'), str(wpath), str(cases_path), str(outp)],
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            report(f'WASM {l} error details match native', len(wasm_blob), [('HANG', f'killed after 30s')])
            continue
        if rc != 0:
            report(f'WASM {l} error details match native', len(wasm_blob), [('EXIT', rc)])
            continue
        w_arr = np.fromfile(outp)
        eq = len(w_arr) == len(nat_arr)
        diff = int((~((w_arr == nat_arr) & (np.signbit(w_arr) == np.signbit(nat_arr)) | (np.isnan(w_arr) & np.isnan(nat_arr)))).sum()) if eq else -1
        report(f'WASM {l} error details match native', len(wasm_blob), [] if diff == 0 else [(f'len {len(w_arr)} vs {len(nat_arr)}, diff {diff}',)])

# 8. size: 5 million rows against exact sums
n = 5_000_000; t = r.normal(size=n) + 1e6; e = r.normal(size=n) * .5; p = t + e; d = t - p; mu = math.fsum(t) / n; den = math.fsum((t - mu)**2)
g = many([(1, 0, 0, t, p, [])], timeout=20.0)[0]; want = [math.fsum(abs(d)) / n, math.fsum(d * d) / n, 1 - math.fsum(d * d) / den]
report('5 million rows: MAE, MSE, R2 within 1e-12', 3, [(g,)] if (isinstance(g, str) or is_err(g)) else [(a, b) for a, b in zip(g, want) if abs(a - b) > 1e-12 * max(1, abs(b))])
g = many([(5, 0, 0, t, p, [])], timeout=20.0)[0]; q = p - math.fsum(p) / n; want = math.fsum((t - mu) * q) / math.sqrt(den * math.fsum(q * q))
report('5 million rows: Pearson within 1e-12', 1, [] if not isinstance(g, str) and not is_err(g) and abs(g[0] - want) < 1e-12 else [(g, want)])

print("seed", SEED, "total wrong", bad); sys.exit(bool(bad))
