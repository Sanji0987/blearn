#!/usr/bin/env node
// Comprehensive Phase 2 Step B verification & proof suite.
//
// Verifies:
//   1. Both `--opt 3` and `--opt z` WASM builds: 0 host imports, raw & gzip-9 size, init latency.
//   2. 100% bit-for-bit native-vs-WASM parity across all exported `bw_*` functions & error records
//      (comparing `blearn_wasm.so` against both `blearn_o3.wasm` and `blearn_oz.wasm`).
//   3. All 6 mandatory Step B proofs:
//        P1. Old handle used after a worker restart (`StaleHandle`, including numeric handle reuse!)
//        P2. Use after free (`InvalidHandle` in both `DatasetHandle` and raw WASM `std.hot`)
//        P3. Running out of memory (`LimitExceeded`, `blood_alloc === 0`, AND real capped-memory
//            WASM OOM `WebAssembly.RuntimeError` trap -> pending rejection + automatic restart)
//        P4. `cancel()` during an in-flight call (immediate rejection + reload notice + restart)
//        P5. Bad CSV errors, non-integer `+/-2^53` column errors, and atomic mutation rollback
//        P6. 1,000 cycles of load, edit, analyze, and free with 0 bytes linear-memory growth
//   4. Frame-coalesced drag helper (`createFrameCoalescer`): 1 update/frame + drops late results.
//   5. Real browser Web Worker verification in `/usr/bin/chromium` over CDP (Firefox/Safari untested).

import { readFileSync, mkdtempSync, rmSync, existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { execFileSync, spawn } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { resolve, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import http from 'node:http';
import assert from 'node:assert/strict';

import {
  BlearnWasmInstance,
  BlearnError,
  ERROR_CODES,
  LIMITS,
  ABI_VERSION,
} from '../web/lib/blearn-abi.mjs';
import { BlearnClient, createFrameCoalescer } from '../web/lib/blearn-client.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const OUT_DIR = resolve(ROOT, 'bench/tmp/wasm_pkg');
const NATIVE_SO = resolve(OUT_DIR, 'blearn_wasm.so');
const WASM_O3 = resolve(OUT_DIR, 'blearn_o3.wasm');
const WASM_OZ = resolve(OUT_DIR, 'blearn_oz.wasm');
const PYTHON = existsSync(resolve(ROOT, '.venv/bin/python')) ? resolve(ROOT, '.venv/bin/python') : 'python3';

function ensureBuilt() {
  execFileSync('mkdir', ['-p', OUT_DIR], { cwd: ROOT });
  execFileSync('blood', ['build', 'blearn.wasm.root', '--emit', 'cdylib', '--release', '-o', NATIVE_SO], {
    cwd: ROOT,
    stdio: 'pipe',
  });
  execFileSync(
    'blood',
    ['build', 'blearn.wasm.root', '--emit', 'cdylib', '--target', 'wasm32-unknown-unknown', '--opt', '3', '-o', WASM_O3],
    { cwd: ROOT, stdio: 'pipe' },
  );
  execFileSync(
    'blood',
    ['build', 'blearn.wasm.root', '--emit', 'cdylib', '--target', 'wasm32-unknown-unknown', '--opt', 'z', '-o', WASM_OZ],
    { cwd: ROOT, stdio: 'pipe' },
  );
}

/**
 * Create a memory-max-capped copy of a WASM binary (only modifying the 1-entry memory section's
 * limits from `[flags=0, min]` to `[flags=1, min, maxPages]`) so real `memory.grow` OOM traps can
 * be reproduced deterministically using ~1.5 MiB of host RAM.
 */
function capWasmMemory(bytes, maxPages) {
  const out = [];
  for (let i = 0; i < 8; i += 1) out.push(bytes[i]);
  let o = 8;
  const readUleb = () => {
    let v = 0;
    let s = 0;
    while (true) {
      const x = bytes[o++];
      v |= (x & 0x7f) << s;
      if (!(x & 0x80)) return v;
      s += 7;
    }
  };
  const pushUleb = (dst, v) => {
    let x = v >>> 0;
    do {
      let b = x & 0x7f;
      x >>>= 7;
      if (x) b |= 0x80;
      dst.push(b);
    } while (x);
  };
  while (o < bytes.length) {
    const id = bytes[o++];
    const sz = readUleb();
    const bodyStart = o;
    const bodyEnd = o + sz;
    if (id === 5) {
      const cnt = readUleb();
      const flags = readUleb();
      const min = readUleb();
      if (flags & 1) readUleb();
      const newBody = [];
      pushUleb(newBody, cnt);
      pushUleb(newBody, flags | 1);
      pushUleb(newBody, min);
      pushUleb(newBody, Math.max(min, maxPages));
      out.push(id);
      pushUleb(out, newBody.length);
      for (const b of newBody) out.push(b);
    } else {
      out.push(id);
      pushUleb(out, sz);
      for (let i = bodyStart; i < bodyEnd; i += 1) out.push(bytes[i]);
    }
    o = bodyEnd;
  }
  return new Uint8Array(out);
}

function toHex(u8) {
  return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString('hex');
}

function collectWasmParityRaw(inst) {
  const e = inst.exports;
  const ctx = inst.contextHandle;
  const enc = new TextEncoder();
  const out = {};

  function record(name, status, skipHandlePrefix = false) {
    const st = status >>> 0;
    if (st === 0) {
      const raw = inst._readResultBytes();
      out[name] = { status: st, hex: toHex(skipHandlePrefix ? raw.subarray(8) : raw) };
      return raw;
    }
    const len = e.bw_error_len(ctx) >>> 0;
    const raw = len > 0
      ? inst.withAlloc(len, 8, (ptr) => {
          assert.equal(e.bw_error_copy(ctx, ptr, len) >>> 0, len);
          return new Uint8Array(e.memory.buffer, ptr, len).slice();
        })
      : new Uint8Array(0);
    out[name] = { status: st, hex: toHex(raw) };
    return raw;
  }

  const csvBytes = enc.encode(
    'x,y,cls,grp\n'
    + '-10.5,2.25,0,100\n'
    + '0.0,4.5,0,100\n'
    + '1.25,4.5,1,200\n'
    + '3.5,8.75,1,200\n'
    + '4.0,9.0,0,300\n'
    + '5.5,12.25,1,300\n'
    + '6.25,14.0,0,100\n'
    + '100.0,-50.0,1,200\n'
    + '7.5,16.5,0,300\n'
    + '8.25,18.0,1,400\n'
    + '9.0,19.5,0,400\n'
    + '10.0,21.0,1,400\n',
  );
  const rawCsv = record(
    'dataset_from_csv',
    inst.withBytes(csvBytes, (p, l) => e.bw_dataset_from_csv(ctx, p, l, 15, 44)),
    true,
  );
  const ds = new DataView(rawCsv.buffer, rawCsv.byteOffset, rawCsv.byteLength).getBigUint64(0, true);

  record('dataset_col_stats_ddof0', e.bw_dataset_col_stats(ctx, ds, 0));
  record('dataset_col_stats_ddof1', e.bw_dataset_col_stats(ctx, ds, 1));
  record('dataset_get_col_0', e.bw_dataset_get_col(ctx, ds, 0));
  record('dataset_extract_int_col_2', e.bw_dataset_extract_int_col(ctx, ds, 2));
  record('dataset_extract_int_col_3', e.bw_dataset_extract_int_col(ctx, ds, 3));
  record('dataset_col_summary_0', e.bw_dataset_col_summary(ctx, ds, 0, 1, 7));
  record('dataset_correlate_0_1_ranks', e.bw_dataset_correlate(ctx, ds, 0, 1, 1));

  record('dataset_set_cell', e.bw_dataset_set_cell(ctx, ds, 7, 0, 25.0));
  const addV = new Float64Array([11.5, 24.0, 0.0, 500.0]);
  record('dataset_add_row', inst.withF64(addV, (p, l) => e.bw_dataset_add_row(ctx, ds, p, l)));
  record('dataset_remove_row', e.bw_dataset_remove_row(ctx, ds, 1));
  record('dataset_col_summary_after_mut', e.bw_dataset_col_summary(ctx, ds, 0, 0, 5));
  record('dataset_correlate_after_mut', e.bw_dataset_correlate(ctx, ds, 0, 1, 0));

  record('dataset_cv_kfold', e.bw_dataset_cv(ctx, ds, 0, 2, 3, 3, 1, 42n));
  record('dataset_cv_stratified', e.bw_dataset_cv(ctx, ds, 1, 2, 3, 3, 1, 42n));
  record('dataset_cv_group', e.bw_dataset_cv(ctx, ds, 2, 2, 3, 3, 0, 0n));
  record('dataset_cv_logo', e.bw_dataset_cv(ctx, ds, 3, 2, 3, 0, 0, 0n));

  assert.equal(e.bw_dataset_free(ctx, ds) >>> 0, 0);

  const mat = new Float64Array([1e15, 2.0, 1e15 + 1.0, 4.0, 1e15 + 3.0, 6.0]);
  const hdr = enc.encode('offset\0target');
  const rawMat = record(
    'dataset_from_matrix',
    inst.withF64(mat, (dp, dl) => inst.withBytes(hdr, (hp, hl) => e.bw_dataset_from_matrix(ctx, dp, dl, 3, 2, hp, hl))),
    true,
  );
  const ds2 = new DataView(rawMat.buffer, rawMat.byteOffset, rawMat.byteLength).getBigUint64(0, true);
  record('dataset_matrix_col_stats', e.bw_dataset_col_stats(ctx, ds2, 1));
  assert.equal(e.bw_dataset_free(ctx, ds2) >>> 0, 0);

  const xs = new Float64Array([-0.0, 0.0, 1e-100, 1.5, 1.5, 2.5, 100.0, -50.0, 3.25]);
  const qs = new Float64Array([0.0, 0.25, 0.5, 0.75, 1.0]);
  record('describe_edge', inst.withF64(xs, (xp, xl) => inst.withF64(qs, (qp, ql) => e.bw_describe(ctx, xp, xl, 1, qp, ql))));
  record('histogram_edge', inst.withF64(xs, (xp, xl) => e.bw_histogram(ctx, xp, xl, 6)));
  record('histogram_const', inst.withF64(new Float64Array([7.0, 7.0, 7.0]), (xp, xl) => e.bw_histogram(ctx, xp, xl, 4)));
  record('boxplot_edge', inst.withF64(xs, (xp, xl) => e.bw_boxplot(ctx, xp, xl)));
  record('rankdata_edge', inst.withF64(xs, (xp, xl) => e.bw_rankdata(ctx, xp, xl)));

  const pBig = new Float64Array([-1e100, 0.0, 1e100]);
  const pSmlX = new Float64Array([-1e-100, 0.0, 1e-100]);
  const pSmlY = new Float64Array([0.0, -1e-100, 1e-100]);
  record('pearsonr_overflow', inst.withF64(pBig, (p, l) => e.bw_pearsonr(ctx, p, l, p, l)));
  record('pearsonr_underflow', inst.withF64(pSmlX, (xp, xl) => inst.withF64(pSmlY, (yp, yl) => e.bw_pearsonr(ctx, xp, xl, yp, yl))));
  const xsRev = new Float64Array(xs).reverse();
  record('spearmanr_ties', inst.withF64(xs, (xp, xl) => inst.withF64(xsRev, (yp, yl) => e.bw_spearmanr(ctx, xp, xl, yp, yl))));

  const labs = new BigInt64Array([0n, 0n, 1n, 1n, 0n, 1n, 0n, 1n]);
  const grps = new BigInt64Array([10n, 10n, 20n, 20n, 10n, 30n, 30n, (1n << 60n) + 7n]);
  const rawSa = record(
    'split_assign_strat',
    inst.withI64(labs, (lp, ll) => e.bw_split_assign(ctx, 1, 8, lp, ll, 3, 1, 12345n)),
  );
  const foldOf = new Uint32Array(rawSa.buffer.slice(rawSa.byteOffset + 8 + 3 * 8, rawSa.byteOffset + 8 + 3 * 8 + 8 * 4));
  record(
    'cv_summary_direct',
    inst.withU32(foldOf, (fp, fl) =>
      inst.withI64(labs, (lp, ll) =>
        inst.withI64(grps, (gp, gl) => e.bw_cv_summary(ctx, fp, fl, 3, 3, lp, ll, gp, gl)))),
  );

  record('err_csv_syntax', inst.withBytes(enc.encode('a\n"1"x\n'), (p, l) => e.bw_dataset_from_csv(ctx, p, l, 15, 44)));
  record('err_csv_ragged', inst.withBytes(enc.encode('a,b\n1,2\n3\n'), (p, l) => e.bw_dataset_from_csv(ctx, p, l, 15, 44)));
  record('err_csv_cell', inst.withBytes(enc.encode('a,b\n1,2\n3,oops\n'), (p, l) => e.bw_dataset_from_csv(ctx, p, l, 15, 44)));
  record('err_csv_nonfinite', inst.withBytes(enc.encode('a,b\n1,2\n3,NaN\n'), (p, l) => e.bw_dataset_from_csv(ctx, p, l, 15, 44)));
  record('err_limit_bins', inst.withF64(xs, (xp, xl) => e.bw_histogram(ctx, xp, xl, 65537)));

  return out;
}

async function expectBlearnError(promiseOrFn, expectedKind, expectedCode) {
  let caught = null;
  try {
    const val = typeof promiseOrFn === 'function' ? promiseOrFn() : promiseOrFn;
    await val;
  } catch (err) {
    caught = err;
  }
  assert.ok(caught instanceof BlearnError, `Expected BlearnError(${expectedKind}), got: ${caught}`);
  assert.equal(caught.kind, expectedKind, `Expected kind=${expectedKind}, got ${caught.kind}: ${caught.message}`);
  if (expectedCode !== undefined) {
    assert.equal(caught.code, expectedCode, `Expected code=${expectedCode}, got ${caught.code}`);
  }
  return caught;
}

async function runChromiumSmokeTest() {
  const chromium = '/usr/bin/chromium';
  if (!existsSync(chromium)) {
    return { skipped: true, reason: '/usr/bin/chromium not found' };
  }

  const testHtml = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>blearn Step B Browser Worker Test</title></head>
<body>
<script type="module">
import { BlearnClient, BlearnError, createFrameCoalescer } from '/web/lib/blearn-client.mjs';

window.__blearnResult = null;
(async () => {
  try {
    const client = await BlearnClient.create('/wasm/blearn_o3.wasm');
    const ds = await client.loadCsv('x,y,cls,grp\\n1,2,0,10\\n2,4,0,20\\n3,6,1,10\\n4,8,1,20\\n');
    await ds.setCell(0, 1, 2.5);
    const dAdd = await ds.addRow([5, 10, 0, 10]);
    const dRem = await ds.removeRow(4);
    const sum = await ds.colSummary(0, { ddof: 0, nBins: 4 });
    const corr = await ds.correlate(0, 1, { includeRanks: true });
    const cvK = await ds.cv({ strategy: 'kfold', labelCol: 2, groupCol: 3, nSplits: 2 });
    const cvG = await ds.cv({ strategy: 'group_kfold', labelCol: 2, groupCol: 3, nSplits: 2 });

    // Exercise real requestAnimationFrame coalescer
    const applied = [];
    const coal = createFrameCoalescer(async (v) => v * 2, {
      onResult: (r) => applied.push(r),
    });
    for (let i = 1; i <= 10; i++) coal.schedule(i);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 40))));

    // Cancel and verify StaleHandle on old handle
    const oldId = ds.id;
    await client.cancel();
    let staleKind = null;
    try { await ds.getColumn(0); } catch (e) { staleKind = e.kind; }
    const ds2 = await client.loadCsv('a\\n10\\n20\\n');
    const reusedId = ds2.id === oldId;
    await ds2.destroy();
    let uafKind = null;
    try { await ds2.getColumn(0); } catch (e) { uafKind = e.kind; }
    const st = await client.stats();
    await client.dispose();

    window.__blearnResult = {
      ok: true,
      rowsAfterAdd: dAdd.rows,
      rowsAfterRem: dRem.rows,
      meanX: sum.mean,
      spearman: corr.spearman,
      ranksLen: corr.ranksX.length,
      kfoldLeaked: cvK.totalLeakedValSamples,
      gkfoldLeaked: cvG.totalLeakedValSamples,
      coalescerApplied: applied,
      coalescerStats: coal.stats(),
      staleKind,
      reusedId,
      uafKind,
      generation: st.generation,
      liveDatasets: st.liveDatasets,
    };
  } catch (err) {
    window.__blearnResult = { ok: false, error: err && err.stack ? err.stack : String(err) };
  }
})();
</script>
</body>
</html>`;

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/' || urlPath === '/test.html') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(testHtml);
      return;
    }
    if (urlPath.startsWith('/web/lib/') && !urlPath.includes('..')) {
      const file = resolve(ROOT, urlPath.slice(1));
      if (existsSync(file)) {
        res.writeHead(200, { 'content-type': 'text/javascript; charset=utf-8' });
        res.end(readFileSync(file));
        return;
      }
    }
    if (urlPath === '/wasm/blearn_o3.wasm') {
      res.writeHead(200, { 'content-type': 'application/wasm' });
      res.end(readFileSync(WASM_O3));
      return;
    }
    res.writeHead(404);
    res.end('Not found');
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  const userDataDir = mkdtempSync(resolve(tmpdir(), 'blearn-chrome-'));
  let proc = null;

  try {
    proc = spawn(
      chromium,
      [
        '--headless=new',
        '--no-sandbox',
        '--disable-gpu',
        '--disable-dev-shm-usage',
        '--remote-debugging-port=0',
        `--user-data-dir=${userDataDir}`,
        'about:blank',
      ],
      { stdio: ['ignore', 'pipe', 'pipe'] },
    );

    const wsUrl = await new Promise((resolveUrl, rejectUrl) => {
      let buf = '';
      const timer = setTimeout(() => rejectUrl(new Error(`Timed out waiting for Chromium DevTools URL. stderr:\n${buf}`)), 15000);
      proc.stderr.on('data', (chunk) => {
        buf += chunk.toString('utf8');
        const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) {
          clearTimeout(timer);
          resolveUrl(m[1]);
        }
      });
      proc.on('exit', (code) => {
        clearTimeout(timer);
        rejectUrl(new Error(`Chromium exited early (${code}):\n${buf}`));
      });
    });

    const httpBase = wsUrl.replace(/^ws:/, 'http:').replace(/\/devtools\/browser\/.*$/, '');
    const versionInfo = await (await fetch(`${httpBase}/json/version`)).json();
    const targets = await (await fetch(`${httpBase}/json/list`)).json();
    const pageTarget = targets.find((t) => t.type === 'page');
    assert.ok(pageTarget && pageTarget.webSocketDebuggerUrl, 'No Chromium page target found');

    const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
    await new Promise((res, rej) => {
      ws.addEventListener('open', res, { once: true });
      ws.addEventListener('error', rej, { once: true });
    });

    let cdpId = 1;
    const cdpPending = new Map();
    const consoleErrors = [];
    const pageExceptions = [];

    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && cdpPending.has(msg.id)) {
        const p = cdpPending.get(msg.id);
        cdpPending.delete(msg.id);
        if (msg.error) p.reject(new Error(msg.error.message));
        else p.resolve(msg.result);
      } else if (msg.method === 'Runtime.exceptionThrown') {
        pageExceptions.push(msg.params.exceptionDetails?.text || 'exception');
      } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
        consoleErrors.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
      }
    });

    const sendCdp = (method, params = {}) =>
      new Promise((resolveCdp, rejectCdp) => {
        const id = cdpId++;
        cdpPending.set(id, { resolve: resolveCdp, reject: rejectCdp });
        ws.send(JSON.stringify({ id, method, params }));
      });

    await sendCdp('Page.enable');
    await sendCdp('Runtime.enable');
    await sendCdp('Page.navigate', { url: `http://127.0.0.1:${port}/test.html` });

    const deadline = Date.now() + 15000;
    let pageRes = null;
    while (Date.now() < deadline) {
      const ev = await sendCdp('Runtime.evaluate', {
        expression: 'window.__blearnResult',
        returnByValue: true,
      });
      if (ev.result?.value != null) {
        pageRes = ev.result.value;
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }

    ws.close();
    assert.ok(pageRes, 'Timed out waiting for Chromium browser test result');
    assert.equal(pageRes.ok, true, `Chromium test failed: ${pageRes.error}`);
    assert.equal(consoleErrors.length, 0, `Chromium console errors: ${consoleErrors.join('; ')}`);
    assert.equal(pageExceptions.length, 0, `Chromium page exceptions: ${pageExceptions.join('; ')}`);
    assert.equal(pageRes.rowsAfterAdd, 5);
    assert.equal(pageRes.rowsAfterRem, 4);
    assert.equal(pageRes.meanX, 2.5);
    assert.ok(Math.abs(pageRes.spearman - 1.0) < 1e-12);
    assert.equal(pageRes.ranksLen, 4);
    assert.equal(pageRes.kfoldLeaked, 4);
    assert.equal(pageRes.gkfoldLeaked, 0);
    assert.deepEqual(pageRes.coalescerApplied, [20]);
    assert.equal(pageRes.coalescerStats.dispatchedCount, 1);
    assert.equal(pageRes.staleKind, 'StaleHandle');
    assert.equal(pageRes.reusedId, true);
    assert.equal(pageRes.uafKind, 'InvalidHandle');
    assert.equal(pageRes.generation, 2);
    assert.equal(pageRes.liveDatasets, 0);

    return {
      skipped: false,
      browser: versionInfo.Browser,
      ...pageRes,
    };
  } finally {
    if (proc) {
      try { proc.kill('SIGKILL'); } catch { /* ignore */ }
    }
    server.close();
    rmSync(userDataDir, { recursive: true, force: true });
  }
}

async function main() {
  console.log('=== Building native .so and WASM (--opt 3 and --opt z) ===');
  ensureBuilt();

  // 1. Binary sizes, 0 host imports, compile/instantiate timing
  const builds = {};
  for (const [label, path] of [['opt3', WASM_O3], ['optz', WASM_OZ]]) {
    const rawBytes = readFileSync(path);
    const gzBytes = gzipSync(rawBytes, { level: 9 });
    const t0 = performance.now();
    const mod = await WebAssembly.compile(rawBytes);
    const compileMs = performance.now() - t0;
    const imports = WebAssembly.Module.imports(mod);
    assert.equal(imports.length, 0, `${label}: expected 0 host imports, got ${imports.length}`);
    const t1 = performance.now();
    const inst = await BlearnWasmInstance.load(mod);
    const instantiateMs = performance.now() - t1;
    const initMemBytes = inst.memoryBytes();
    inst.dispose();
    builds[label] = {
      rawBytes: rawBytes.byteLength,
      gzipBytes: gzBytes.byteLength,
      hostImports: imports.length,
      compileMs: Number(compileMs.toFixed(2)),
      instantiateMs: Number(instantiateMs.toFixed(2)),
      initialMemoryBytes: initMemBytes,
    };
  }
  console.log('WASM builds:', JSON.stringify(builds, null, 2));

  // 2. Native-vs-WASM bit-for-bit parity (both --opt 3 and --opt z)
  console.log('\n=== Native vs WASM Bit-for-Bit Parity ===');
  const nativeJson = execFileSync(PYTHON, [resolve(ROOT, 'wasm/native_parity.py'), NATIVE_SO], {
    cwd: ROOT,
    encoding: 'utf8',
  });
  const nativeParity = JSON.parse(nativeJson);
  const opNames = Object.keys(nativeParity);
  assert.ok(opNames.length >= 30, `Expected >= 30 parity cases, got ${opNames.length}`);

  for (const [label, path] of [['opt3', WASM_O3], ['optz', WASM_OZ]]) {
    const inst = await BlearnWasmInstance.load(path);
    const wasmParity = collectWasmParityRaw(inst);
    inst.dispose();
    for (const op of opNames) {
      assert.deepEqual(
        wasmParity[op],
        nativeParity[op],
        `Native vs WASM (${label}) bit-level mismatch on '${op}'`,
      );
    }
    console.log(`PASS: ${label} matched native bit-for-bit on ${opNames.length}/${opNames.length} ABI operations & error records`);
  }

  // 3. Proof 1: Old handle used after a worker restart (including exact numeric handle reuse!)
  console.log('\n=== Proof 1: Old handle used after worker restart ===');
  {
    const client = await BlearnClient.create(WASM_O3);
    assert.equal(client.generation, 1);
    const ds1 = await client.loadCsv('a,b\n1,10\n2,20\n');
    const id1 = ds1.id;
    await client.cancel();
    assert.equal(client.generation, 2);

    // Load a new dataset in generation 2 and confirm the new worker reissued the EXACT same numeric handle ID!
    const ds2 = await client.loadCsv('a,b\n100,200\n300,400\n');
    assert.equal(ds2.id, id1, 'Expected fresh worker to reissue numeric std.hot handle ID');

    const eGet = await expectBlearnError(ds1.getColumn(0), 'StaleHandle', ERROR_CODES.StaleHandle);
    const eSet = await expectBlearnError(ds1.setCell(0, 0, 999), 'StaleHandle', ERROR_CODES.StaleHandle);
    const eFree = await expectBlearnError(ds1.destroy(), 'StaleHandle', ERROR_CODES.StaleHandle);

    // Confirm ds2 in generation 2 was completely unaffected by stale ds1 calls!
    const col0 = await ds2.getColumn(0);
    assert.deepEqual(Array.from(col0), [100, 300]);
    await ds2.destroy();
    await client.dispose();
    console.log(`PASS [Proof 1]: reissued numeric handle id=${id1} (gen1 vs gen2); stale get/set/destroy all rejected: "${eGet.message}"`);
    assert.equal(eSet.details.handleGeneration, 1);
    assert.equal(eFree.details.currentGeneration, 2);
  }

  // 4. Proof 2: Use after free (both JS DatasetHandle and raw WASM std.hot generation tag)
  console.log('\n=== Proof 2: Use after free ===');
  {
    const client = await BlearnClient.create(WASM_O3);
    const ds = await client.loadMatrix([1, 2, 3, 4], 2, 2, ['u', 'v']);
    const freedId = ds.id;
    await ds.destroy();
    assert.equal(ds.destroyed, true);
    const eJs = await expectBlearnError(ds.getColumn(0), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    await expectBlearnError(ds.setCell(0, 0, 5), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    await expectBlearnError(ds.addRow([5, 6]), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    await expectBlearnError(ds.removeRow(0), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    await expectBlearnError(ds.destroy(), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    await client.dispose();

    // Direct raw WASM proof bypassing JS DatasetHandle.destroyed flag:
    const raw = await BlearnWasmInstance.load(WASM_O3);
    const meta = raw.datasetFromMatrix([1, 2, 3, 4], 2, 2, ['u', 'v']);
    raw.datasetFree(meta.handle);
    const eWasmGet = await expectBlearnError(() => raw.datasetGetColumn(meta.handle, 0), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    const eWasmFree = await expectBlearnError(() => raw.datasetFree(meta.handle), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    const eWrongType = await expectBlearnError(() => raw.datasetGetColumn(raw.contextHandle, 0), 'InvalidHandle', ERROR_CODES.InvalidHandle);
    raw.dispose();
    assert.equal(eWasmGet.details.handle, meta.handle);
    assert.equal(eWasmFree.details.handle, meta.handle);
    assert.equal(eWrongType.details.handle, raw.contextHandle);
    console.log(`PASS [Proof 2]: JS handle UAF -> "${eJs.message}"; raw WASM std.hot UAF -> "${eWasmGet.message}"; wrong-type handle -> "${eWrongType.message}"`);
    assert.ok(freedId !== 0n);
  }

  // 5. Proof 3: Running out of memory (limits + blood_alloc === 0 + real WASM OOM trap recovery)
  console.log('\n=== Proof 3: Running out of memory (limits, blood_alloc === 0, real trap + restart) ===');
  {
    // 3a: Input limits reject cleanly before allocation
    const raw = await BlearnWasmInstance.load(WASM_O3);
    const eLim = await expectBlearnError(() => raw.histogram([1, 2, 3], LIMITS.MAX_HISTOGRAM_BINS + 1), 'LimitExceeded', ERROR_CODES.LimitExceeded);

    // 3b: blood_alloc returning 0 caught cleanly without writing to address 0
    const meta = raw.datasetFromMatrix([10, 20], 2, 1, ['k']);
    const eNullAlloc = await expectBlearnError(() => raw.alloc(0xF000_0000, 8), 'OutOfMemory', ERROR_CODES.OutOfMemory);
    // Dataset still completely intact after non-trapping blood_alloc === 0!
    assert.deepEqual(Array.from(raw.datasetGetColumn(meta.handle, 0)), [10, 20]);
    raw.datasetFree(meta.handle);
    raw.dispose();

    // 3c: Real memory.grow == -1 WASM OOM trap inside a live BlearnClient Worker (capped to 24 pages = 1.5 MiB)
    const cappedBytes = capWasmMemory(readFileSync(WASM_O3), 24);
    const client = await BlearnClient.create(cappedBytes);
    assert.equal(client.generation, 1);
    const keepDs = await client.loadMatrix([1, 2, 3, 4], 2, 2, ['a', 'b']);
    const chunk = new Float64Array(30_000); // 240 KiB input + 240 KiB Matrix clone exceeds 24-page (1.5 MiB) cap

    // Send an OOM-triggering allocation AND a second queued call behind it:
    const pTrap = client.loadMatrix(chunk, 30_000, 1);
    const pQueued = client.describe([1, 2, 3]);
    const [eTrap, eQueued] = await Promise.all([
      expectBlearnError(pTrap, 'WasmTrap', ERROR_CODES.WasmTrap),
      expectBlearnError(pQueued, 'WasmTrap', ERROR_CODES.WasmTrap),
    ]);
    assert.match(eTrap.message, /worker restarted and existing datasets must be reloaded/i);
    assert.equal(client.generation, 2, 'Worker must auto-restart and increment generation after trap');

    // Old handle from before OOM trap is now StaleHandle
    const eStale = await expectBlearnError(keepDs.getColumn(0), 'StaleHandle', ERROR_CODES.StaleHandle);

    // Fresh worker (gen 2) is immediately usable!
    const afterRes = await client.describe([10, 20, 30], { quantiles: [0.5] });
    assert.equal(afterRes.mean, 20);
    assert.equal(afterRes.quantiles[0], 20);
    const afterStats = await client.stats();
    assert.equal(afterStats.generation, 2);
    assert.equal(afterStats.liveDatasets, 0);
    await client.dispose();
    console.log(
      `PASS [Proof 3]: limit -> "${eLim.message}"; blood_alloc===0 -> "${eNullAlloc.message}"; `
      + `real 1.5MiB WASM OOM trap -> "${eTrap.message}" (queued rejected too: ${eQueued.kind}, old handle: ${eStale.kind}, gen2 recovery ok)`,
    );
  }

  // 6. Proof 4: cancel() during an in-flight call
  console.log('\n=== Proof 4: cancel() during an in-flight call ===');
  {
    const client = await BlearnClient.create(WASM_O3);
    const ds = await client.loadCsv('x,y\n1,2\n3,4\n');
    const n = 400_000;
    const x = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      x[i] = Math.sin(i * 0.013);
      y[i] = Math.cos(i * 0.017);
    }

    const t0 = performance.now();
    const pHeavy = expectBlearnError(client.spearmanr(x, y), 'Cancelled', ERROR_CODES.Cancelled);
    const pQueued = expectBlearnError(client.describe([1, 2, 3]), 'Cancelled', ERROR_CODES.Cancelled);
    // Give the worker 5 ms to begin executing spearmanr in WASM, then cancel.
    await new Promise((r) => setTimeout(r, 5));
    const cancelPromise = client.cancel();

    const [eHeavy, eQueued] = await Promise.all([pHeavy, pQueued]);
    const cancelRejectMs = performance.now() - t0;
    assert.match(eHeavy.message, /datasets must be reloaded/i);
    assert.match(eQueued.message, /datasets must be reloaded/i);
    await cancelPromise;

    assert.equal(client.generation, 2);
    const eOld = await expectBlearnError(ds.getColumn(0), 'StaleHandle', ERROR_CODES.StaleHandle);
    const okVal = await client.pearsonr([1, 2, 3], [2, 4, 6]);
    assert.ok(Math.abs(okVal - 1.0) < 1e-12);
    await client.dispose();
    console.log(
      `PASS [Proof 4]: in-flight spearmanr(400k) + queued call cancelled in ${cancelRejectMs.toFixed(1)} ms -> "${eHeavy.message}"; `
      + `old handle -> ${eOld.kind}; gen2 recovered cleanly`,
    );
  }

  // 7. Proof 5: Bad CSV errors, +/-2^53 integer checks, and atomic mutation rollback
  console.log('\n=== Proof 5: Bad CSV errors, +/-2^53 integer validation, and atomic mutations ===');
  {
    const client = await BlearnClient.create(WASM_O3);

    const eSyn1 = await expectBlearnError(client.loadCsv('a\n"1"x\n'), 'CsvSyntax', ERROR_CODES.CsvSyntax);
    assert.deepEqual(eSyn1.details, { line: 2, byteOffset: 6 });

    const eSyn2 = await expectBlearnError(client.loadCsv('a,b\n1,"2"x\n'), 'CsvSyntax', ERROR_CODES.CsvSyntax);
    assert.deepEqual(eSyn2.details, { line: 2, byteOffset: 10 });

    const eRag = await expectBlearnError(client.loadCsv('a,b\n1,2\n3\n'), 'CsvRagged', ERROR_CODES.CsvRagged);
    assert.deepEqual(eRag.details, { line: 3, expectedCols: 2, actualCols: 1 });

    const eCell1 = await expectBlearnError(client.loadCsv('a,b\n1,2\n3,text\n'), 'CsvCell', ERROR_CODES.CsvCell);
    assert.deepEqual(eCell1.details, { line: 3, col: 1 });

    const eCell2 = await expectBlearnError(client.loadCsv('a\n1\n""\n3\n'), 'CsvCell', ERROR_CODES.CsvCell);
    assert.deepEqual(eCell2.details, { line: 3, col: 0 });

    const eNan = await expectBlearnError(client.loadCsv('a,b\n1,2\n3,NaN\n'), 'NonFinite', ERROR_CODES.NonFinite);
    assert.deepEqual(eNan.details, { index: 3 });

    const eEmpty = await expectBlearnError(client.loadCsv('a,b\n'), 'Empty', ERROR_CODES.Empty);

    // Non-integer class/group column validation (fractional + beyond +/-2^53)
    const dsInt = await client.loadCsv('x,cls,grp\n1.5,0,10\n2.5,1.5,10\n3.5,1,9007199254740994\n');
    const eFrac = await expectBlearnError(dsInt.extractIntColumn(1), 'NonIntegerCell', ERROR_CODES.NonIntegerCell);
    assert.deepEqual(eFrac.details, { line: 3, col: 1 });
    assert.match(eFrac.message, /line 3, col 1/i);

    const eBig = await expectBlearnError(
      dsInt.cv({ strategy: 'group_kfold', groupCol: 2, nSplits: 2 }),
      'NonIntegerCell',
      ERROR_CODES.NonIntegerCell,
    );
    assert.deepEqual(eBig.details, { line: 4, col: 2 });
    assert.match(eBig.message, /line 4, col 2/i);

    // Blank-line-shifted CSV reports exact physical line (line 4, not 3), and headerless TSV reports line 1
    const dsBlank = await client.loadCsv('x,cls\n\n1,0\n2,1.5\n');
    const eBlank = await expectBlearnError(dsBlank.extractIntColumn(1), 'NonIntegerCell', ERROR_CODES.NonIntegerCell);
    assert.deepEqual(eBlank.details, { line: 4, col: 1 });
    await dsBlank.destroy();

    const dsNoHdr = await client.loadCsv('1.5\t2\n3\t4\n', { hasHeader: false, delimiter: '\t' });
    assert.deepEqual(Array.from(dsNoHdr.headers), ['c0', 'c1']);
    const eNoHdr = await expectBlearnError(dsNoHdr.extractIntColumn(0), 'NonIntegerCell', ERROR_CODES.NonIntegerCell);
    assert.deepEqual(eNoHdr.details, { line: 1, col: 0 });
    await dsNoHdr.destroy();

    // Exact +/-2^53 boundary is accepted!
    await dsInt.setCell(2, 2, 9007199254740992);
    const ints = await dsInt.extractIntColumn(2);
    assert.deepEqual(Array.from(ints), [10n, 10n, 9007199254740992n]);

    // Atomic mutation failures leave dataset completely unchanged
    const before0 = Array.from(await dsInt.getColumn(0));
    const before1 = Array.from(await dsInt.getColumn(1));
    const before2 = Array.from(await dsInt.getColumn(2));

    await expectBlearnError(dsInt.setCell(99, 0, 1.0), 'IndexOutOfBounds', ERROR_CODES.IndexOutOfBounds);
    await expectBlearnError(dsInt.setCell(0, 1, Number.NaN), 'NonFinite', ERROR_CODES.NonFinite);
    await expectBlearnError(dsInt.setCell(0, 1, Number.POSITIVE_INFINITY), 'NonFinite', ERROR_CODES.NonFinite);
    await expectBlearnError(dsInt.addRow([1, 2]), 'Shape', ERROR_CODES.Shape);
    await expectBlearnError(dsInt.addRow([1, Number.NaN, 3]), 'NonFinite', ERROR_CODES.NonFinite);
    await expectBlearnError(dsInt.removeRow(3), 'IndexOutOfBounds', ERROR_CODES.IndexOutOfBounds);
    assert.equal(dsInt.rows, 3);
    assert.deepEqual(Array.from(await dsInt.getColumn(0)), before0);
    assert.deepEqual(Array.from(await dsInt.getColumn(1)), before1);
    assert.deepEqual(Array.from(await dsInt.getColumn(2)), before2);

    // Removing down to 1 row succeeds; removing sole remaining row fails Empty without mutating
    await dsInt.removeRow(2);
    await dsInt.removeRow(1);
    assert.equal(dsInt.rows, 1);
    await expectBlearnError(dsInt.removeRow(0), 'Empty', ERROR_CODES.Empty);
    assert.equal(dsInt.rows, 1);
    assert.deepEqual(Array.from(await dsInt.getColumn(0)), [1.5]);

    await dsInt.destroy();
    await client.dispose();
    console.log(
      `PASS [Proof 5]: CsvSyntax=${JSON.stringify(eSyn1.details)}, CsvRagged=${JSON.stringify(eRag.details)}, `
      + `CsvCell=${JSON.stringify(eCell1.details)}, NonFinite=${JSON.stringify(eNan.details)}, Empty=${eEmpty.kind}, `
      + `NonIntegerCell(frac)=${JSON.stringify(eFrac.details)}, NonIntegerCell(>2^53)=${JSON.stringify(eBig.details)}, `
      + `atomic rollback verified`,
    );
  }

  // 8. Proof 6: 1,000 cycles of load, edit, analyze, and free with zero memory growth
  console.log('\n=== Proof 6: 1,000 cycles of load, edit, analyze, and free ===');
  {
    const client = await BlearnClient.create(WASM_O3);
    const lines = ['x,y,cls,grp'];
    for (let i = 0; i < 200; i += 1) {
      lines.push(`${(i * 0.5).toFixed(2)},${(i * 1.25 - 10).toFixed(2)},${i % 2},${i % 10}`);
    }
    const csvStr = lines.join('\n') + '\n';

    const memSamples = {};
    const t0 = performance.now();
    for (let cycle = 1; cycle <= 1000; cycle += 1) {
      const ds = await client.loadCsv(csvStr);
      await ds.setCell(cycle % 200, 0, cycle * 0.125);
      await ds.addRow([cycle, cycle * 2, cycle % 2, cycle % 10]);
      await ds.removeRow(200);
      await ds.colSummary(0, { ddof: 1, nBins: 16 });
      await ds.correlate(0, 1, { includeRanks: false });
      await ds.cv({ strategy: 'group_kfold', labelCol: 2, groupCol: 3, nSplits: 5 });
      await ds.destroy();
      if (cycle === 1 || cycle === 10 || cycle === 100 || cycle === 500 || cycle === 1000) {
        const st = await client.stats();
        memSamples[cycle] = { memoryBytes: st.memoryBytes, liveDatasets: st.liveDatasets };
      }
    }
    const elapsedMs = performance.now() - t0;
    const growth = memSamples[1000].memoryBytes - memSamples[10].memoryBytes;
    assert.equal(memSamples[1000].liveDatasets, 0, 'Expected 0 live datasets after 1,000 cycles');
    assert.equal(growth, 0, `Expected 0 bytes memory growth from cycle 10 to 1000, got ${growth}`);
    await client.dispose();
    // Also verify `--opt z` boots and executes cleanly through BlearnClient
    const ozClient = await BlearnClient.create(WASM_OZ);
    const ozDesc = await ozClient.describe([1, 2, 3, 4], { ddof: 1, quantiles: [0.5] });
    assert.equal(ozDesc.mean, 2.5);
    assert.equal(ozDesc.quantiles[0], 2.5);
    await ozClient.dispose();
    console.log(
      `PASS [Proof 6]: 1,000 full load/edit/summary/correlate/cv/free cycles in ${elapsedMs.toFixed(1)} ms; `
      + `mem@10=${memSamples[10].memoryBytes} B, mem@100=${memSamples[100].memoryBytes} B, `
      + `mem@500=${memSamples[500].memoryBytes} B, mem@1000=${memSamples[1000].memoryBytes} B `
      + `(growth=${growth} B, liveDatasets=${memSamples[1000].liveDatasets}; optz client verified)`,
    );
  }

  // 9. Frame coalescer unit verification (Item 6: <= 1 update/frame + drops late results)
  console.log('\n=== Frame Coalescer Verification ===');
  {
    const frames = [];
    const applied = [];
    const resolvers = [];
    const coal = createFrameCoalescer(
      (payload) => new Promise((res) => resolvers.push({ payload, res })),
      {
        scheduleFrame: (cb) => {
          frames.push(cb);
          return () => {
            const idx = frames.indexOf(cb);
            if (idx >= 0) frames.splice(idx, 1);
          };
        },
        onResult: (result) => applied.push(result),
      },
    );

    // Burst of 20 drag events in Frame 1 -> only 1 dispatch with latest payload (20)
    for (let i = 1; i <= 20; i += 1) coal.schedule(i);
    assert.equal(frames.length, 1);
    frames.shift()();
    assert.equal(resolvers.length, 1);
    assert.equal(resolvers[0].payload, 20);

    // Burst of 15 drag events in Frame 2 -> dispatches payload 35 BEFORE Frame 1 finishes!
    for (let i = 21; i <= 35; i += 1) coal.schedule(i);
    assert.equal(frames.length, 1);
    frames.shift()();
    assert.equal(resolvers.length, 2);
    assert.equal(resolvers[1].payload, 35);

    // Out-of-order completion: Frame 2 finishes first, then Frame 1 arrives late!
    resolvers[1].res('result-35');
    await Promise.resolve();
    await Promise.resolve();
    resolvers[0].res('stale-result-20');
    await Promise.resolve();
    await Promise.resolve();

    // Verify cancel() discards any pending frame and drops any in-flight resolution
    coal.schedule(99);
    assert.equal(frames.length, 1);
    coal.cancel();
    assert.equal(frames.length, 0);

    const st = coal.stats();
    assert.deepEqual(applied, ['result-35']);
    assert.equal(st.scheduledCount, 36);
    assert.equal(st.dispatchedCount, 2);
    assert.equal(st.appliedCount, 1);
    assert.equal(st.droppedStaleCount, 1);
    console.log('PASS [FrameCoalescer]:', JSON.stringify(st), 'applied:', applied);
  }

  // 10. Real Chromium Browser Web Worker Smoke Test
  console.log('\n=== Real Browser Web Worker Verification (Chromium) ===');
  const chromeRes = await runChromiumSmokeTest();
  console.log('PASS [Chromium]:', JSON.stringify(chromeRes));
  console.log('Note: Firefox and Safari are untested (not installed in this environment).');
  console.log('\nALL STEP B VERIFICATION CHECKS PASSED');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
