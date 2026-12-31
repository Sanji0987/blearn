#!/usr/bin/env python3
"""Independent check of blearn's public API. Usage: fuzz.py <dir with native.so o3.wasm oz.wasm> [cases per group] [seed]

Expected values come from exact fractions where possible (mean, variance, MAE, MSE, R2, Pearson, ROC curve and AUC),
otherwise from sklearn/NumPy/SciPy. Output lengths, error details, and all option combinations are checked.
Every native and WASM call has a timeout (reporting HANG and leaving no process behind). Both WASM builds must match native bit for bit."""
import atexit, ctypes as ct, math, os, pickle, random, select, signal, struct, subprocess, sys, time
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
CAP = 1 << 16
CALL_TIMEOUT = 5.0
WASM_TIMEOUT = 60.0
ERR = {
    1: 'Empty', 2: 'Shape', 3: 'DimensionOverflow', 4: 'NonFinite', 5: 'IndexOutOfBounds',
    6: 'BadOption', 7: 'Singular', 8: 'NotConverged', 9: 'CsvSyntax', 10: 'CsvRagged', 11: 'CsvCell',
}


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


class NativeWorker:
    """Persistent forked worker with per-call timeout so hanging or crashing calls never stall or leak processes."""
    def __init__(self, so_path: str):
        self.so_path = so_path
        self.pid = None
        self.req_wr = None
        self.rep_rd = None
        atexit.register(self.close)

    def _start(self):
        req_rd, req_wr = os.pipe()
        rep_rd, rep_wr = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.setpgrp()
            ct.CDLL(None).prctl(4, 0)  # PR_SET_DUMPABLE off
            os.close(req_wr); os.close(rep_rd)
            lib = ct.CDLL(self.so_path); lib.bp_run.restype = ct.c_uint32
            out = np.empty(CAP, dtype=np.float64)
            v = lambda arr: (ct.c_void_p(arr.ctypes.data), ct.c_size_t(arr.size))
            try:
                while True:
                    hdr = bytearray()
                    while len(hdr) < 4:
                        ch = os.read(req_rd, 4 - len(hdr))
                        if not ch:
                            os._exit(0)
                        hdr.extend(ch)
                    sz = struct.unpack('<I', hdr)[0]
                    body = bytearray()
                    while len(body) < sz:
                        ch = os.read(req_rd, sz - len(body))
                        if not ch:
                            os._exit(0)
                        body.extend(ch)
                    op, p1, p2, a, b, c = pickle.loads(body)
                    n = lib.bp_run(ct.c_uint32(op), ct.c_double(p1), ct.c_double(p2), *v(a), *v(b), *v(c), *v(out))
                    if n >= 0xFFFFFF00:
                        code = int(n - 0xFFFFFF00)
                        nf = int(out[0])
                        res = ('ERR', code, tuple(int(x) for x in out[1:1 + nf]))
                    else:
                        if n > CAP:
                            n = 0
                        res = out[:n].copy()
                    payload = pickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL)
                    write_all(rep_wr, struct.pack('<I', len(payload)) + payload)
            except BaseException:
                os._exit(1)
        os.close(req_rd); os.close(rep_wr)
        self.pid = pid; self.req_wr = req_wr; self.rep_rd = rep_rd

    def _kill_and_reap(self):
        if self.pid is not None:
            try:
                os.killpg(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                os.waitpid(self.pid, 0)
            except ChildProcessError:
                pass
            self.pid = None
        for fd in (self.req_wr, self.rep_rd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.req_wr = None; self.rep_rd = None

    def close(self):
        if self.pid is not None:
            if self.req_wr is not None:
                try:
                    os.close(self.req_wr)
                except OSError:
                    pass
                self.req_wr = None
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                wp, _ = os.waitpid(self.pid, os.WNOHANG)
                if wp == self.pid:
                    self.pid = None
                    break
                time.sleep(0.01)
            self._kill_and_reap()

    def call(self, op, p1, p2, a, b, c, timeout=CALL_TIMEOUT):
        if self.pid is None:
            self._start()
        payload = pickle.dumps((op, p1, p2, a, b, c), protocol=pickle.HIGHEST_PROTOCOL)
        try:
            write_all(self.req_wr, struct.pack('<I', len(payload)) + payload)
        except BrokenPipeError:
            self._kill_and_reap()
            return 'CRASH'
        deadline = time.monotonic() + timeout
        hdr = recv_exact(self.rep_rd, 4, deadline)
        if hdr is None:
            self._kill_and_reap()
            return 'HANG'
        if hdr == b'':
            self._kill_and_reap()
            return 'CRASH'
        sz = struct.unpack('<I', hdr)[0]
        body = recv_exact(self.rep_rd, sz, deadline)
        if body is None:
            self._kill_and_reap()
            return 'HANG'
        if body == b'':
            self._kill_and_reap()
            return 'CRASH'
        return pickle.loads(body)


worker = NativeWorker(str(D / 'native.so'))
hang_by_op = {}


def run(op, p1, p2, a, b, c):
    a, b, c = (np.array(x, dtype=np.float64).ravel() for x in (a, b, c))
    enc = np.concatenate([[op, p1, p2, a.size, b.size, c.size], a, b, c])
    if hang_by_op.get(op, 0) >= 2:
        return enc, 'HANG'
    res = worker.call(op, p1, p2, a, b, c)
    if isinstance(res, str) and res == 'HANG':
        hang_by_op[op] = hang_by_op.get(op, 0) + 1
    return enc, res


def encode_native_res(res):
    if isinstance(res, tuple) and res and res[0] == 'ERR':
        _, code, fields = res
        return np.array([-float(code), float(len(fields)), *(float(f) for f in fields)], dtype=np.float64)
    return np.concatenate([[float(len(res))], res])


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
    c, g = run(*args)
    if isinstance(g, str):
        record(group + ' status', False, g, 'ok', args[:3])
        return
    blob.append(c); native.append(encode_native_res(g))
    if isinstance(g, tuple) and g[0] == 'ERR':
        record(group + ' output length', False, (ERR.get(g[1], g[1]), g[2]), len(want), args[:3])
        return
    record(group + ' output length', len(g) == len(want), len(g), len(want), args[:3])
    if len(g) == len(want):
        for x, (nm, w, rel, ab) in zip(g, want): record(f'{group} {nm}', same(float(x), float(w), rel, ab), float(x), float(w), (args[0], args[1], args[2], *[np.ravel(z)[:4].tolist() for z in args[3:]]))


def case_err(group, name, args, want_err_name, want_fields=()):
    c, g = run(*args)
    if isinstance(g, str):
        record(f'{group} {name}', False, g, (want_err_name, want_fields), args[:3])
        return
    blob.append(c); native.append(encode_native_res(g))
    ok = isinstance(g, tuple) and g[0] == 'ERR' and ERR.get(g[1]) == want_err_name and g[2] == want_fields
    got_desc = (ERR.get(g[1], g[1]), g[2]) if isinstance(g, tuple) and g[0] == 'ERR' else ('OK', len(g))
    record(f'{group} {name}', ok, got_desc, (want_err_name, want_fields), args[:3])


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
def weights(n, force=None):
    k = force if force is not None else rng.choice(['none', 'plain', 'zeros', 'wide', 'extreme'])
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

# Multi-output regression: cover EVERY MultiOutput mode x weights/no weights (and R2 force_finite on/off)
REQUIRED_MO_COMBOS = (
    [('MAE', m, None, wt) for m in ('uniform', 'raw') for wt in ('unweighted', 'weighted')]
    + [('MSE', m, None, wt) for m in ('uniform', 'raw') for wt in ('unweighted', 'weighted')]
    + [('R2', m, ff, wt) for m in ('uniform', 'variance_weighted', 'raw') for ff in (True, False) for wt in ('unweighted', 'weighted')]
)
combo_counts = {('multi-output', *c): 0 for c in REQUIRED_MO_COMBOS}
mo_iters = max(N, 4)
for idx in range(mo_iters):
    n = rng.choice([2, 3, 5, 9, 33]); m = rng.choice([1, 2, 3, 5]); T = np.empty((n, m)); P = T.copy(); sc = rng.choice([2, 150])
    for j in range(m):
        s = 10**rng.uniform(-sc, sc); T[:, j] = nr.normal(size=n) * s
        if (idx < 4 and j == 0) or rng.random() < .15: T[:, j] = T[0, j]
        P[:, j] = T[:, j] + nr.normal(size=n) * s * rng.choice([0, .5]) if rng.random() < .85 else T[:, j].mean()
    if idx in (0, 2): w = weights(n, force='none')
    elif idx in (1, 3): w = weights(n, force=rng.choice(['plain', 'zeros', 'wide', 'extreme']))
    else: w = weights(n)
    wt_tag = 'weighted' if w.size else 'unweighted'
    cs = [reg(T[:, j], P[:, j], w if w.size else np.ones(n)) for j in range(m)]
    want = [('MAE', fp(sum(c[0] for c in cs) / m), 1e-11, 0), ('MSE', fp(sum(c[1] for c in cs) / m), 1e-10, 0)]
    want += [('R2 ' + nm, fp(combine(cs, f, v)), 1e-9, 1e-9) for nm, f, v in [('uniform', 1, 0), ('variance-weighted', 1, 1), ('uniform raw', 0, 0), ('variance-weighted raw', 0, 1)]]
    want += [('MAE per output', fp(c[0]), 1e-11, 0) for c in cs] + [('MSE per output', fp(c[1]), 1e-10, 0) for c in cs]
    want += [('R2 per output', fp(r2(c, f)), 1e-9, 1e-9) for f in (1, 0) for c in cs]
    case(f'multi-output {wt_tag}', (2, m, 0, T, P, w), want)
    for metric in ('MAE', 'MSE'):
        for mode in ('uniform', 'raw'):
            combo_counts[('multi-output', metric, mode, None, wt_tag)] += 1
    for mode in ('uniform', 'variance_weighted', 'raw'):
        for ff in (True, False):
            combo_counts[('multi-output', 'R2', mode, ff, wt_tag)] += 1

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

# Multiclass ROC AUC: cover EVERY mode x average x weights/no weights (12 combinations: 8 valid + 4 rejected)
MC_COMBOS = [
    ('ovr', 'macro', 'unweighted', 1, True),
    ('ovr', 'macro', 'weighted', 1, True),
    ('ovr', 'weighted', 'unweighted', 2, True),
    ('ovr', 'weighted', 'weighted', 2, True),
    ('ovr', 'micro', 'unweighted', 3, True),
    ('ovr', 'micro', 'weighted', 3, True),
    ('ovo', 'macro', 'unweighted', 4, True),
    ('ovo', 'macro', 'weighted', 4, False),
    ('ovo', 'weighted', 'unweighted', 5, True),
    ('ovo', 'weighted', 'weighted', 5, False),
    ('ovo', 'micro', 'unweighted', 6, False),
    ('ovo', 'micro', 'weighted', 6, False),
]
for mode, avg, wt, _, _ in MC_COMBOS:
    combo_counts[('multiclass ROC', mode, avg, wt)] = 0
mc_iters = max(N // 5, len(MC_COMBOS))
for idx in range(mc_iters):
    mode, avg, wt, p2_code, is_valid = MC_COMBOS[idx % len(MC_COMBOS)]
    k = rng.randint(3, 5); n = rng.randint(4 * k, 80)
    cl = np.sort(nr.choice(np.arange(-30, 30), k, replace=False))
    # Imbalanced class probabilities so macro != weighted on every dataset
    probs = np.arange(1, k + 1, dtype=float) ** 2; probs /= probs.sum()
    y = np.concatenate([cl, nr.choice(cl, n - k, p=probs)]); nr.shuffle(y)
    s = np.exp(nr.normal(size=(n, k))); s /= s.sum(1, keepdims=True)
    w = nr.uniform(.1, 3, n) if wt == 'weighted' else np.empty(0)
    sw = w if w.size else None
    if is_valid:
        want_v = roc_auc_score(y, s, multi_class=mode, average=avg, sample_weight=sw)
        case('multiclass ROC', (4, k, p2_code, y, s, w), [(f'{mode.upper()} {avg} {wt}', want_v, 0, 1e-11)])
    else:
        case_err('multiclass ROC', f'{mode.upper()} {avg} {wt} rejected', (4, k, p2_code, y, s, w), 'BadOption', ())
    # Also run the all-options bundle (p2 = 0) on every valid dataset and compare every output with sklearn.
    want_all = [(f'all OVR {a} {wt}', roc_auc_score(y, s, multi_class='ovr', average=a, sample_weight=sw), 0, 1e-11) for a in ('macro', 'weighted', 'micro')]
    if sw is None:
        want_all += [(f'all OVO {a} {wt}', roc_auc_score(y, s, multi_class='ovo', average=a), 0, 1e-11) for a in ('macro', 'weighted')]
    case('multiclass ROC all', (4, k, 0, y, s, w), want_all)
    combo_counts[('multiclass ROC', mode, avg, wt)] += 1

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

# blearn.viz: histogram (exact np.histogram match), boxplot_summary (Tukey 1.5*IQR), cv_fold_summary
for idx in range(N):
    n = size()
    if idx % 10 == 0:
        # Constant data (including 0.0, -0.0, moderate finite constants)
        v0 = rng.choice([-12.5, -0.0, 0.0, 1.0, 42.0, 1e6])
        x = np.full(n, v0, dtype=np.float64)
    elif idx % 10 == 1:
        # Exact bin-boundary values
        nb_tmp = rng.randint(1, 16)
        x = np.linspace(rng.uniform(-50, 0), rng.uniform(1, 50), max(2, n))
    else:
        x = values(n)[1]
        # Avoid ranges that NumPy itself rejects (delta overflow or unresolvable constant >= 1e17)
        span = float(x.max() - x.min())
        if not math.isfinite(span) or (span == 0.0 and abs(float(x[0])) >= 1e15):
            x = nr.normal(size=n) * 10**rng.uniform(-100, 100)
    n_bins = rng.choice([1, 2, 3, 4, 5, 7, 10, 16, 32, 64])
    try:
        cnt_int, ed = np.histogram(x, bins=n_bins)
    except ValueError:
        x = nr.normal(size=n) * 10.0
        cnt_int, ed = np.histogram(x, bins=n_bins)
    # Exact interval membership against NumPy's bin edges; equals cnt_int on every normal range,
    # and avoids NumPy's 1-step subnormal bug where positive values land in negative bins.
    cnt, _ = np.histogram(x, bins=ed)
    if float(ed[-1] - ed[0]) / n_bins >= 1e-300:
        assert np.array_equal(cnt, cnt_int), f'unexpected normal-range NumPy mismatch: {cnt} vs {cnt_int}'
    want_h = [('n_bins', n_bins, 0, 0)] + [('count', float(c), 0, 0) for c in cnt] + [('edge', float(e), 0, 0) for e in ed]
    case('viz histogram', (11, n_bins, 0, x, [], []), want_h)

    # Boxplot summary: exact blearn linear quantiles (verified against np.quantile) + Tukey 1.5 * IQR whiskers
    sx = np.sort(x)
    def bl_q(q):
        if len(sx) == 1:
            return float(sx[0])
        pos = q * (len(sx) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return float(sx[lo])
        frac = pos - lo
        diff = float(sx[hi]) - float(sx[lo])
        return float(sx[lo]) + frac * diff if math.isfinite(diff) else (1.0 - frac) * float(sx[lo]) + frac * float(sx[hi])
    q0, q1, med, q3, q4 = (bl_q(q) for q in (0.0, 0.25, 0.5, 0.75, 1.0))
    np_qs = np.quantile(x, [0.0, 0.25, 0.5, 0.75, 1.0])
    s_bp = float(np.max(np.abs(x)))
    for bv, nv in zip((q0, q1, med, q3, q4), np_qs):
        assert same(bv, float(nv), 1e-11, max(1e-13 * s_bp, 5e-324))
    iqr = float(q3 - q1)
    span_iqr = 1.5 * iqr
    if math.isfinite(span_iqr):
        lo_f, hi_f = float(q1 - span_iqr), float(q3 + span_iqr)
        out_mask = (x < lo_f) | (x > hi_f)
    else:
        q1_s, q3_s = 0.25 * float(q1), 0.25 * float(q3)
        slo, shi = q1_s - 1.5 * (q3_s - q1_s), q3_s + 1.5 * (q3_s - q1_s)
        out_mask = (0.25 * x < slo) | (0.25 * x > shi)
    inliers = x[~out_mask]
    w_lo = float(q1) if (inliers.size == 0 or float(inliers.min()) > float(q1)) else float(inliers.min())
    w_hi = float(q3) if (inliers.size == 0 or float(inliers.max()) < float(q3)) else float(inliers.max())
    out_idx = np.flatnonzero(out_mask)
    want_bp = [
        ('min', q0, 0, 0), ('q1', q1, 0, 0), ('median', med, 0, 0),
        ('q3', q3, 0, 0), ('max', q4, 0, 0), ('iqr', iqr, 0, 0),
        ('lower_whisker', w_lo, 0, 0), ('upper_whisker', w_hi, 0, 0),
        ('outlier_count', float(len(out_idx)), 0, 0),
    ] + [('outlier_index', float(i), 0, 0) for i in out_idx]
    case('viz boxplot', (12, 0, 0, x, [], []), want_bp)

for idx in range(N // 2):
    n = rng.randint(8, 120)
    k = rng.randint(2, min(8, n))
    fold_of = nr.integers(0, k, size=n)
    flags = idx % 4  # 0=neither, 1=labels, 2=groups, 3=both
    has_l = bool(flags & 1)
    has_g = bool(flags & 2)
    labels = nr.choice(np.arange(-10, 10), size=n) if has_l else np.empty(0, dtype=np.int64)
    groups = nr.choice(np.arange(-15, 15), size=n) if has_g else np.empty(0, dtype=np.int64)

    val_cnts = [int((fold_of == f).sum()) for f in range(k)]
    tr_cnts = [n - vc for vc in val_cnts]
    want_cv = [('n_splits', k, 0, 0), ('n_samples', n, 0, 0)]
    want_cv += [('train_count', tc, 0, 0) for tc in tr_cnts] + [('val_count', vc, 0, 0) for vc in val_cnts]
    if has_l:
        cls = sorted(set(int(v) for v in labels))
        cls_tot = [int((labels == c).sum()) for c in cls]
        fcc = [int(((fold_of == f) & (labels == c)).sum()) for f in range(k) for c in cls]
        want_cv += [('n_classes', len(cls), 0, 0)] + [('class_id', c, 0, 0) for c in cls]
        want_cv += [('class_total', ct_v, 0, 0) for ct_v in cls_tot] + [('fold_class_count', fc, 0, 0) for fc in fcc]
    else:
        want_cv += [('n_classes', 0, 0, 0)]
    if has_g:
        g_folds = {}
        for f, g_v in zip(fold_of, groups):
            g_folds.setdefault(int(g_v), set()).add(int(f))
        leaked_set = {gv for gv, fs in g_folds.items() if len(fs) > 1}
        leaked_sorted = sorted(leaked_set)
        is_leaked = [1 if int(g_v) in leaked_set else 0 for g_v in groups]
        leaked_per_fold = [sum(is_leaked[i] for i in range(n) if fold_of[i] == f) for f in range(k)]
        want_cv += [('n_groups', len(g_folds), 0, 0), ('n_leaked_groups', len(leaked_sorted), 0, 0)]
        want_cv += [('leaked_group', gv, 0, 0) for gv in leaked_sorted]
        want_cv += [('leaked_per_fold', lf, 0, 0) for lf in leaked_per_fold]
        want_cv += [('total_leaked', sum(is_leaked), 0, 0)]
        want_cv += [('sample_is_leaked', fl, 0, 0) for fl in is_leaked]
    else:
        want_cv += [('n_groups', 0, 0, 0), ('n_leaked_groups', 0, 0, 0)]
        want_cv += [('leaked_per_fold', 0, 0, 0) for _ in range(k)]
        want_cv += [('total_leaked', 0, 0, 0)]
    case('viz cv_summary', (13, k, flags, fold_of, labels, groups), want_cv)

worker.close()
missing_combos = [c for c, cnt in combo_counts.items() if cnt == 0]
for c in missing_combos:
    record('option combination coverage', False, 0, '>=1', c)

print(f'seed {SEED}: {len(blob)} cases, {sum(checks.values())} values checked, {sum(wrong.values())} wrong')
print(f'  option combinations covered: {len(combo_counts) - len(missing_combos)}/{len(combo_counts)} (min {min(combo_counts.values())} cases/combo)')
for k in checks: print(f'  {k:42} {checks[k]:8} checked {wrong.get(k, 0):6} wrong')
for k, v in first.items(): print(f'  FIRST {k}: got {v[0]!r} want {v[1]!r} input {v[2]}')
bad = bool(wrong) or bool(missing_combos) or bool(hang_by_op)

if blob:
    np.concatenate(blob).tofile(D / 'cases.bin'); nat = np.concatenate(native)
    for l in ('o3', 'oz'):
        if not (D / f'{l}.wasm').exists(): print(f'  WASM {l}: MISSING'); bad = True; continue
        proc = subprocess.Popen(
            ['node', str(HERE / 'run_wasm.mjs'), str(D / f'{l}.wasm'), str(D / 'cases.bin'), str(D / f'{l}.bin')],
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=WASM_TIMEOUT)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            print(f'  WASM {l}: HANG (killed after {WASM_TIMEOUT}s)'); bad = True; continue
        if rc != 0:
            print(f'  WASM {l}: FAILED (exit {rc})'); bad = True; continue
        w = np.fromfile(D / f'{l}.bin'); eq = len(w) == len(nat)
        diff = int((~((w == nat) & (np.signbit(w) == np.signbit(nat)) | (np.isnan(w) & np.isnan(nat)))).sum()) if eq else -1
        print(f'  WASM {l}: {len(w)} values, native {len(nat)}, differing {diff}'); bad |= diff != 0
sys.exit(bad)
