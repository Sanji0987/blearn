#!/usr/bin/env node
// Empirical WASM feasibility probe: verifies zero host imports, binary size (raw + gzip),
// init latency, bit-for-bit native-vs-WASM equivalence (including full-output SHA-256),
// apples-to-apples GroupKFold.split vs assign timing, JS<->WASM copy overhead,
// simd128 mul+add vs fma speed & catastrophic-cancellation demonstration, and memory stability.

import { readFileSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { gzipSync } from 'node:zlib';
import { performance } from 'node:perf_hooks';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const wasmPath = process.argv[2] || resolve(ROOT, 'bench/tmp/blearn_probe_o3.wasm');
const dataDir = resolve(ROOT, 'bench/tmp/data');

const bytes = readFileSync(wasmPath);
const gz = gzipSync(bytes, { level: 9 });

const tComp0 = performance.now();
const mod = await WebAssembly.compile(bytes);
const compileMs = performance.now() - tComp0;

const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) {
  throw new Error(`Expected 0 host imports, got ${imports.length}: ${JSON.stringify(imports)}`);
}

const tInst0 = performance.now();
const inst = await WebAssembly.instantiate(mod, {});
const instMs = performance.now() - tInst0;
const e = inst.exports;
if (typeof e.__wasm_call_ctors === 'function') e.__wasm_call_ctors();

const u64 = (v) => BigInt.asUintN(64, BigInt(v));
const approx = (a, b, tol = 1e-10) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= tol + tol * Math.abs(b);

function allocCopy(typedArr, align = 8) {
  const nBytes = typedArr.byteLength;
  const ptr = e.blood_alloc(nBytes, align) >>> 0;
  if (ptr === 0 && nBytes > 0) throw new Error(`blood_alloc(${nBytes}) failed`);
  // Always construct view from current e.memory.buffer in case memory.grow detached prior buffers.
  new Uint8Array(e.memory.buffer, ptr, nBytes).set(
    new Uint8Array(typedArr.buffer, typedArr.byteOffset, nBytes),
  );
  return { ptr, nBytes, len: typedArr.length };
}

function freeBuf(buf) {
  if (buf.ptr !== 0) e.blood_free(buf.ptr, buf.nBytes);
}

function checkScalar(name, got, want, tol = 1e-10) {
  if (!approx(got, want, tol)) {
    throw new Error(`WASM mismatch on ${name}: got=${got}, want=${want}`);
  }
}

// 1. Edge-case correctness checks (identical to native regression cases)
{
  const a1 = allocCopy(new Float64Array([-1e100, 0, 1e100]));
  checkScalar('pearson_1e100', e.bp_pearsonr(a1.ptr, a1.len, a1.ptr, a1.len), 1.0);
  freeBuf(a1);

  const u1 = allocCopy(new Float64Array([-1e-100, 0, 1e-100]));
  const u2 = allocCopy(new Float64Array([0, -1e-100, 1e-100]));
  checkScalar('pearson_1e_100', e.bp_pearsonr(u1.ptr, u1.len, u2.ptr, u2.len), 0.5);
  freeBuf(u1); freeBuf(u2);

  const rt = allocCopy(new Float64Array([1e16, 1e16, 1e16 + 2]));
  const rp = allocCopy(new Float64Array([1e16, 1e16, 1e16]));
  checkScalar('r2_1e16', e.bp_r2_score(rt.ptr, rt.len, rp.ptr, rp.len), -0.5);
  freeBuf(rt); freeBuf(rp);

  const yl = allocCopy(new BigInt64Array([2n, 2n, 4n, 4n]));
  const ys = allocCopy(new Float64Array([0.1, 0.4, 0.35, 0.8]));
  checkScalar('roc_auc_2_4', e.bp_roc_auc(yl.ptr, yl.len, ys.ptr, ys.len), 0.75);
  freeBuf(yl); freeBuf(ys);

  const bx = allocCopy(new Float64Array([1, 2, 3, 4]));
  const by = allocCopy(new Float64Array([10, 20, 30, 40]));
  checkScalar('blas_ddot', e.bp_blas_ddot(bx.ptr, bx.len, by.ptr, by.len), 300.0);
  freeBuf(bx); freeBuf(by);
}

// 1b. Empirical FMA vs mul+add catastrophic cancellation demonstration:
// Dot([1e8, 1e8 + 1, 0, 0], [-1e8, 1e8 - 1, 0, 0]) == -1e16 + (1e16 - 1) == -1 exactly.
// Under separate mul+add, fl((1e8+1)*(1e8-1)) rounds to 1e16 (ULP=2), cancelling to 0!
let cancelDemo;
{
  const cx = allocCopy(new Float64Array([1e8, 1e8 + 1.0, 0.0, 0.0]));
  const cy = allocCopy(new Float64Array([-1e8, 1e8 - 1.0, 0.0, 0.0]));
  // Note: lane-wise accumulation in f64x4 puts index 0 and index 1 in separate lanes before reduce_add;
  // put canceling terms in the SAME SIMD lane (indices 0 and 4) to expose intra-lane FMA vs mul+add!
  freeBuf(cx); freeBuf(cy);
  const cx8 = allocCopy(new Float64Array([1e8, 0.0, 0.0, 0.0, 1e8 + 1.0, 0.0, 0.0, 0.0]));
  const cy8 = allocCopy(new Float64Array([-1e8, 0.0, 0.0, 0.0, 1e8 - 1.0, 0.0, 0.0, 0.0]));
  const exactFma = e.bp_dot_simd_fma(cx8.ptr, cx8.len, cy8.ptr, cy8.len);
  const naiveMulAdd = e.bp_dot_simd_mul_add(cx8.ptr, cx8.len, cy8.ptr, cy8.len);
  freeBuf(cx8); freeBuf(cy8);
  cancelDemo = { exact: -1.0, fma: exactFma, mul_add: naiveMulAdd };
  if (exactFma !== -1.0) throw new Error(`Expected FMA cancellation probe == -1.0, got ${exactFma}`);
}

// 2. Shared 100k dataset throughput, copy overhead, SIMD FMA micro-probe & native equivalence
function loadF64(name) {
  const b = readFileSync(resolve(dataDir, name));
  return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8);
}
function loadI64(name) {
  const b = readFileSync(resolve(dataDir, name));
  return new BigInt64Array(b.buffer, b.byteOffset, b.byteLength / 8);
}

const xMatArr = loadF64('X_100kx40.f64');
const xCorrArr = loadF64('x_corr_100k.f64');
const yRegT = allocCopy(loadF64('y_reg_true_100k.f64'));
const yRegP = allocCopy(loadF64('y_reg_pred_100k.f64'));
const yBin = allocCopy(loadI64('y_bin_100k.i64'));
const sBin = allocCopy(loadF64('s_bin_100k.f64'));
const xCorr = allocCopy(xCorrArr);
const yCorr = allocCopy(loadF64('y_corr_100k.f64'));
const gBal = allocCopy(loadI64('g_bal_500_100k.i64'));
const xMat = allocCopy(xMatArr);
const csvPlainBytes = readFileSync(resolve(dataDir, 'csv_plain_100kx10.csv'));
const csvBuf = allocCopy(new Uint8Array(csvPlainBytes.buffer, csvPlainBytes.byteOffset, csvPlainBytes.byteLength), 1);

function timeMed(fn, warmups = 3, runs = 15) {
  for (let i = 0; i < warmups; i++) fn();
  const arr = [];
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    fn();
    arr.push(performance.now() - t0);
  }
  arr.sort((a, b) => a - b);
  return {
    median: Number(arr[Math.floor(arr.length / 2)].toFixed(4)),
    iqr: Number((arr[Math.floor(runs * 0.75)] - arr[Math.floor(runs * 0.25)]).toFixed(4)),
  };
}

const r2Val = e.bp_r2_score(yRegT.ptr, yRegT.len, yRegP.ptr, yRegP.len);
const rocVal = e.bp_roc_auc(yBin.ptr, yBin.len, sBin.ptr, sBin.len);
const pearVal = e.bp_pearsonr(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len);
const spearVal = e.bp_spearmanr(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len);
const gkfAssignHash = u64(e.bp_group_kfold_assign_hash(gBal.ptr, gBal.len, 5));
const gkfSplitHash = u64(e.bp_group_kfold_split_hash(gBal.ptr, gBal.len, 5));
const gkfFullSplitHash = u64(e.bp_group_kfold_full_split_hash(gBal.ptr, gBal.len, 5));
const csvSha256 = u64(e.bp_csv_parse_sha256(csvBuf.ptr, csvBuf.len));
const cmvCheck = e.bp_col_mean_var_sum(xMat.ptr, xMat.len, 100000, 40);
const dotMulAddVal = e.bp_dot_simd_mul_add(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len);
const dotFmaVal = e.bp_dot_simd_fma(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len);
checkScalar('dot_mul_add_vs_fma', dotMulAddVal, dotFmaVal, 1e-11);

const timings = {
  r2_score_100k_ms: timeMed(() => e.bp_r2_score(yRegT.ptr, yRegT.len, yRegP.ptr, yRegP.len)),
  pearsonr_100k_ms: timeMed(() => e.bp_pearsonr(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len)),
  col_means_and_vars_100kx40_ms: timeMed(() => e.bp_col_mean_var_sum(xMat.ptr, xMat.len, 100000, 40), 1, 5),
  roc_auc_100k_ms: timeMed(() => e.bp_roc_auc(yBin.ptr, yBin.len, sBin.ptr, sBin.len)),
  spearmanr_100k_ms: timeMed(() => e.bp_spearmanr(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len)),
  group_kfold5_assign_only_100k_ms: timeMed(() => e.bp_group_kfold_assign_hash(gBal.ptr, gBal.len, 5)),
  group_kfold5_full_split_100k_ms: timeMed(() => e.bp_group_kfold_split_timing(gBal.ptr, gBal.len, 5)),
  parse_csv_100kx10_ms: timeMed(() => e.bp_csv_parse_timing(csvBuf.ptr, csvBuf.len), 1, 5),
  micro_dot_simd_mul_add_100k_ms: timeMed(() => e.bp_dot_simd_mul_add(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len)),
  micro_dot_simd_fma_100k_ms: timeMed(() => e.bp_dot_simd_fma(xCorr.ptr, xCorr.len, yCorr.ptr, yCorr.len)),
  transfer_alloc_copy_free_800kb_ms: timeMed(() => { const b = allocCopy(xCorrArr); freeBuf(b); }),
  transfer_alloc_copy_free_32mb_ms: timeMed(() => { const b = allocCopy(xMatArr); freeBuf(b); }, 1, 7),
};

// 3. Repeated-execution memory leak test (100 alloc + compute + free cycles of 100k floats)
const memBeforeLeak = e.memory.buffer.byteLength;
for (let i = 0; i < 100; i++) {
  const b1 = allocCopy(xCorrArr);
  const b2 = allocCopy(xCorrArr);
  const v = e.bp_pearsonr(b1.ptr, b1.len, b2.ptr, b2.len);
  if (!approx(v, 1.0, 1e-12)) throw new Error(`leak loop mismatch: ${v}`);
  freeBuf(b1);
  freeBuf(b2);
}
const memAfterLeak = e.memory.buffer.byteLength;

// Free main buffers
[yRegT, yRegP, yBin, sBin, xCorr, yCorr, gBal, xMat, csvBuf].forEach(freeBuf);

// 4. Native-vs-WASM equivalence check against native benchmark binaries (mandatory; never skip)
const nativeCheck = {};
const nativeBins = ['core_bench', 'metrics_bench', 'split_bench'].map((b) => resolve(ROOT, 'bench/tmp', b));
for (const binPath of nativeBins) {
  if (!existsSync(binPath)) {
    throw new Error(`Missing native benchmark binary ${binPath}; run bench/run_all.py first`);
  }
}

const natS = {};
const natH = {};
for (const binPath of nativeBins) {
  const rawJson = execFileSync(binPath, [], { cwd: ROOT, encoding: 'utf8' });
  const parsed = JSON.parse(rawJson);
  for (const s of parsed.verify_scalars) {
    if (s.name in natS) throw new Error(`Duplicate native scalar ${s.name} in ${binPath}`);
    natS[s.name] = s.value;
  }
  // Extract exact 64-bit unsigned integer hashes before JS Number truncation (>2^53).
  for (const m of rawJson.matchAll(/\{"name":"([^"]+)","hash":(\d+)\}/g)) {
    if (m[1] in natH) throw new Error(`Duplicate native hash ${m[1]} in ${binPath}`);
    natH[m[1]] = m[2];
  }
}

const pairs = [
  ['r2_normal', r2Val, natS.r2_normal],
  ['roc_normal', rocVal, natS.roc_normal],
  ['pearson_normal', pearVal, natS.pearson_normal],
  ['spearman_normal', spearVal, natS.spearman_normal],
  ['cmv_mean_var_check', cmvCheck, natS.cmv_mean_sum + natS.cmv_var_sum],
];
for (const [k, wv, nv] of pairs) {
  if (!Number.isFinite(wv) || !Number.isFinite(nv)) {
    throw new Error(`Non-finite native-vs-WASM mismatch on ${k}: native=${nv}, wasm=${wv}`);
  }
  const absDiff = Math.abs(wv - nv);
  const relDiff = absDiff / Math.max(1.0, Math.abs(nv));
  if (relDiff > 1e-12) {
    throw new Error(`Native-vs-WASM mismatch on ${k}: native=${nv}, wasm=${wv}, rel=${relDiff}`);
  }
  nativeCheck[k] = { abs_diff: absDiff, rel_diff: relDiff };
}

const hashPairs = [
  ['group5_bal_assign_hash', gkfAssignHash, 'group5_bal_hash'],
  ['group5_bal_split_hash', gkfSplitHash, 'group5_bal_hash'],
  ['group5_bal_full_split_hash', gkfFullSplitHash, 'group5_bal_full_split_hash'],
  ['csv_plain_full_sha256', csvSha256, 'csv_plain_sha256'],
];
for (const [checkName, wasmHash, natKey] of hashPairs) {
  if (!(natKey in natH)) {
    throw new Error(`Missing native hash ${natKey} required for ${checkName}`);
  }
  if (wasmHash.toString() !== natH[natKey]) {
    throw new Error(`Native-vs-WASM hash mismatch on ${checkName}: native=${natH[natKey]}, wasm=${wasmHash}`);
  }
  nativeCheck[checkName] = 'EXACT_MATCH';
}

const expectedNativeChecks = [
  'r2_normal',
  'roc_normal',
  'pearson_normal',
  'spearman_normal',
  'cmv_mean_var_check',
  'group5_bal_assign_hash',
  'group5_bal_split_hash',
  'group5_bal_full_split_hash',
  'csv_plain_full_sha256',
];
for (const key of expectedNativeChecks) {
  if (!(key in nativeCheck)) {
    throw new Error(`Expected native-vs-WASM comparison was not performed: ${key}`);
  }
}
if (Object.keys(nativeCheck).length !== expectedNativeChecks.length) {
  throw new Error(
    `Native-vs-WASM comparison count mismatch: got ${Object.keys(nativeCheck).length}, expected ${expectedNativeChecks.length}`,
  );
}

console.log(JSON.stringify({
  wasm_path: wasmPath,
  node_version: process.version,
  imports_count: imports.length,
  raw_bytes: bytes.length,
  gzip_bytes: gz.length,
  compile_ms: Number(compileMs.toFixed(2)),
  instantiate_ms: Number(instMs.toFixed(2)),
  linear_mem_before_leak_mb: Number((memBeforeLeak / (1024 * 1024)).toFixed(2)),
  linear_mem_after_100_cycles_mb: Number((memAfterLeak / (1024 * 1024)).toFixed(2)),
  fma_cancellation_probe: cancelDemo,
  native_vs_wasm_equivalence: nativeCheck,
  timings,
}, null, 2));
