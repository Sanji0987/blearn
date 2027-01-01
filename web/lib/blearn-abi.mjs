// Low-level freestanding WebAssembly ABI wrapper for `blearn` (Phase 2 Step B).
//
// Invariants:
// - Zero host imports verified on `WebAssembly.Module`.
// - Every call passes an explicit `ctx: u64` handle; no mutable globals.
// - Never caches TypedArray views across WASM calls (`memory.grow` detaches buffers).
// - Always checks `blood_alloc(...) === 0` before writing and frees in `finally`.
// - Input sizes and bin/quantile counts are bounded to fail cleanly before OOM traps.

export const ABI_VERSION = 1;

export const LIMITS = Object.freeze({
  MAX_ELEMENTS: 10_000_000,
  MAX_ROWS: 2_000_000,
  MAX_COLS: 10_000,
  MAX_CSV_BYTES: 67_108_864,
  MAX_HISTOGRAM_BINS: 65_536,
  MAX_QUANTILES: 4_096,
  MAX_SAFE_INT: 9_007_199_254_740_992, // 2^53
});

export const STATUS_OK = 0;
export const COPY_FAILED = 0xFFFF_FFFF;

export const ERROR_CODES = Object.freeze({
  Empty: 1,
  Shape: 2,
  DimensionOverflow: 3,
  NonFinite: 4,
  IndexOutOfBounds: 5,
  BadOption: 6,
  Singular: 7,
  NotConverged: 8,
  CsvSyntax: 9,
  CsvRagged: 10,
  CsvCell: 11,
  InvalidHandle: 100,
  HandleTableFull: 101,
  LimitExceeded: 102,
  NonIntegerCell: 103,
  // Client / worker lifecycle error codes
  StaleHandle: 200,
  Cancelled: 201,
  OutOfMemory: 202,
  WasmTrap: 203,
  AbiMismatch: 204,
  WorkerError: 205,
  InvalidArgument: 206,
});

const CODE_TO_KIND = Object.freeze(
  Object.fromEntries(Object.entries(ERROR_CODES).map(([k, v]) => [v, k])),
);

export const CV_STRATEGIES = Object.freeze({
  kfold: 0,
  stratified_kfold: 1,
  group_kfold: 2,
  leave_one_group_out: 3,
});

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: true });

/**
 * Structured error produced by the `blearn` WASM ABI or JS Web Worker client.
 */
export class BlearnError extends Error {
  /**
   * @param {string} kind
   * @param {number} code
   * @param {string} message
   * @param {Record<string, unknown>} [details]
   * @param {bigint[]} [rawFields]
   */
  constructor(kind, code, message, details = {}, rawFields = []) {
    super(message);
    this.name = 'BlearnError';
    this.kind = kind;
    this.code = code;
    this.details = details;
    this.rawFields = rawFields;
  }

  toJSON() {
    return {
      kind: this.kind,
      code: this.code,
      message: this.message,
      details: serializeBigInts(this.details),
      rawFields: this.rawFields.map((x) => x.toString()),
    };
  }

  static fromJSON(obj) {
    if (!obj || typeof obj !== 'object') {
      return new BlearnError('WorkerError', ERROR_CODES.WorkerError, String(obj));
    }
    const rawFields = Array.isArray(obj.rawFields)
      ? obj.rawFields.map((s) => BigInt(s))
      : [];
    const details = deserializeBigInts(obj.details ?? {});
    return new BlearnError(
      String(obj.kind ?? 'WorkerError'),
      Number(obj.code ?? ERROR_CODES.WorkerError),
      String(obj.message ?? 'Unknown blearn error'),
      details,
      rawFields,
    );
  }
}

function serializeBigInts(value) {
  if (typeof value === 'bigint') {
    return { __blearn_bigint__: value.toString() };
  }
  if (Array.isArray(value)) {
    return value.map(serializeBigInts);
  }
  if (value && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = serializeBigInts(v);
    }
    return out;
  }
  return value;
}

function deserializeBigInts(value) {
  if (Array.isArray(value)) {
    return value.map(deserializeBigInts);
  }
  if (value && typeof value === 'object') {
    if (typeof value.__blearn_bigint__ === 'string' && Object.keys(value).length === 1) {
      return BigInt(value.__blearn_bigint__);
    }
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = deserializeBigInts(v);
    }
    return out;
  }
  return value;
}

function u64ToSafeNum(v, label) {
  if (v > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new BlearnError(
      'AbiMismatch',
      ERROR_CODES.AbiMismatch,
      `ABI integer field '${label}' exceeds JS safe integer range (${v})`,
    );
  }
  return Number(v);
}

function u64ArrayToUint32(dv, offset, len, label) {
  const out = new Uint32Array(len);
  for (let i = 0; i < len; i += 1) {
    const v = dv.getBigUint64(offset + i * 8, true);
    if (v > 0xFFFF_FFFFn) {
      throw new BlearnError(
        'AbiMismatch',
        ERROR_CODES.AbiMismatch,
        `ABI count/index '${label}[${i}]' exceeds u32 (${v})`,
      );
    }
    out[i] = Number(v);
  }
  return out;
}

function readF64Array(bytes, offset, len) {
  if (len === 0) return new Float64Array(0);
  // Copy out of the backing buffer slice so the returned Float64Array has byteOffset 0
  // and owns a compact, transferable ArrayBuffer.
  return new Float64Array(bytes.buffer.slice(bytes.byteOffset + offset, bytes.byteOffset + offset + len * 8));
}

function readI64Array(bytes, offset, len) {
  if (len === 0) return new BigInt64Array(0);
  return new BigInt64Array(bytes.buffer.slice(bytes.byteOffset + offset, bytes.byteOffset + offset + len * 8));
}

function readU32Array(bytes, offset, len) {
  if (len === 0) return new Uint32Array(0);
  return new Uint32Array(bytes.buffer.slice(bytes.byteOffset + offset, bytes.byteOffset + offset + len * 4));
}

function formatErrorFromRecord(code, count, f0, f1, f2) {
  const kind = CODE_TO_KIND[code] ?? 'WorkerError';
  const rawFields = [f0, f1, f2].slice(0, count);
  const n0 = count >= 1 && code !== ERROR_CODES.InvalidHandle ? Number(f0) : 0;
  const n1 = count >= 2 ? Number(f1) : 0;
  const n2 = count >= 3 ? Number(f2) : 0;

  switch (code) {
    case ERROR_CODES.Empty:
      return new BlearnError(kind, code, 'Input or dataset is empty', {}, rawFields);
    case ERROR_CODES.Shape:
      return new BlearnError(
        kind,
        code,
        `Shape mismatch: expected ${n0}, got ${n1}`,
        { expected: n0, actual: n1 },
        rawFields,
      );
    case ERROR_CODES.DimensionOverflow:
      return new BlearnError(kind, code, 'Matrix dimension overflow', {}, rawFields);
    case ERROR_CODES.NonFinite:
      return new BlearnError(
        kind,
        code,
        `Non-finite value (NaN or Infinity) at flat index ${n0}`,
        { index: n0 },
        rawFields,
      );
    case ERROR_CODES.IndexOutOfBounds:
      return new BlearnError(
        kind,
        code,
        `Index ${n0} out of bounds for length ${n1}`,
        { index: n0, len: n1 },
        rawFields,
      );
    case ERROR_CODES.BadOption:
      return new BlearnError(kind, code, 'Invalid option or parameter value', {}, rawFields);
    case ERROR_CODES.Singular:
      return new BlearnError(kind, code, 'Singular system or degenerate input', {}, rawFields);
    case ERROR_CODES.NotConverged:
      return new BlearnError(
        kind,
        code,
        `Algorithm did not converge after ${n0} iterations`,
        { iterations: n0 },
        rawFields,
      );
    case ERROR_CODES.CsvSyntax:
      return new BlearnError(
        kind,
        code,
        `CSV syntax error at line ${n0}, byte offset ${n1}`,
        { line: n0, byteOffset: n1 },
        rawFields,
      );
    case ERROR_CODES.CsvRagged:
      return new BlearnError(
        kind,
        code,
        `Ragged CSV row at line ${n0}: expected ${n1} columns, got ${n2}`,
        { line: n0, expectedCols: n1, actualCols: n2 },
        rawFields,
      );
    case ERROR_CODES.CsvCell:
      return new BlearnError(
        kind,
        code,
        `Invalid numeric CSV cell at line ${n0}, col ${n1} (0-based)`,
        { line: n0, col: n1 },
        rawFields,
      );
    case ERROR_CODES.InvalidHandle:
      return new BlearnError(
        kind,
        code,
        `Invalid or freed handle (${f0})`,
        { handle: f0 },
        rawFields,
      );
    case ERROR_CODES.HandleTableFull:
      return new BlearnError(
        kind,
        code,
        'WASM handle table is full; free unused datasets before creating new ones',
        {},
        rawFields,
      );
    case ERROR_CODES.LimitExceeded:
      return new BlearnError(
        kind,
        code,
        `Input size ${n1} exceeds WASM safety limit ${n0}`,
        { limit: n0, actual: n1 },
        rawFields,
      );
    case ERROR_CODES.NonIntegerCell:
      return new BlearnError(
        kind,
        code,
        `Non-integer value at line ${n0}, col ${n1} (0-based): class and group columns must be whole numbers within +/-2^53`,
        { line: n0, col: n1 },
        rawFields,
      );
    default:
      return new BlearnError(
        kind,
        code,
        `WASM call failed with status code ${code}`,
        {},
        rawFields,
      );
  }
}

export function resolveStrategyCode(strategy) {
  if (typeof strategy === 'number') {
    if (!Number.isInteger(strategy) || strategy < 0 || strategy > 3) {
      throw new BlearnError(
        'BadOption',
        ERROR_CODES.BadOption,
        `Unknown CV strategy code: ${strategy}`,
      );
    }
    return strategy;
  }
  if (typeof strategy === 'string') {
    const key = strategy.trim().toLowerCase();
    if (key in CV_STRATEGIES) return CV_STRATEGIES[key];
  }
  throw new BlearnError(
    'BadOption',
    ERROR_CODES.BadOption,
    `Unknown CV strategy: ${String(strategy)}`,
  );
}

function toFloat64Array(input, label) {
  if (input instanceof Float64Array) return input;
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    const out = new Float64Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const v = input[i];
      if (typeof v !== 'number') {
        throw new BlearnError(
          'InvalidArgument',
          ERROR_CODES.InvalidArgument,
          `Expected finite/numeric entries in '${label}', got ${typeof v} at index ${i}`,
        );
      }
      out[i] = v;
    }
    return out;
  }
  throw new BlearnError(
    'InvalidArgument',
    ERROR_CODES.InvalidArgument,
    `Expected Float64Array or number[] for '${label}'`,
  );
}

function toBigInt64Array(input, label) {
  if (input instanceof BigInt64Array) return input;
  if (input instanceof Int32Array || input instanceof Uint32Array) {
    const out = new BigInt64Array(input.length);
    for (let i = 0; i < input.length; i += 1) out[i] = BigInt(input[i]);
    return out;
  }
  if (Array.isArray(input)) {
    const out = new BigInt64Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const v = input[i];
      if (typeof v === 'bigint') {
        if (v < -(1n << 63n) || v > (1n << 63n) - 1n) {
          throw new BlearnError(
            'InvalidArgument',
            ERROR_CODES.InvalidArgument,
            `Integer value out of i64 range in '${label}' at index ${i}`,
          );
        }
        out[i] = v;
      } else if (typeof v === 'number') {
        if (!Number.isFinite(v) || Math.trunc(v) !== v || Math.abs(v) > LIMITS.MAX_SAFE_INT) {
          throw new BlearnError(
            'InvalidArgument',
            ERROR_CODES.InvalidArgument,
            `Expected whole number within +/-2^53 in '${label}' at index ${i}, got ${v}`,
          );
        }
        out[i] = BigInt(v);
      } else {
        throw new BlearnError(
          'InvalidArgument',
          ERROR_CODES.InvalidArgument,
          `Expected integer in '${label}' at index ${i}, got ${typeof v}`,
        );
      }
    }
    return out;
  }
  throw new BlearnError(
    'InvalidArgument',
    ERROR_CODES.InvalidArgument,
    `Expected BigInt64Array, Int32Array, or integer array for '${label}'`,
  );
}

function toUint32Array(input, label) {
  if (input instanceof Uint32Array) return input;
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    const out = new Uint32Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const v = Number(input[i]);
      if (!Number.isInteger(v) || v < 0 || v > 0xFFFF_FFFF) {
        throw new BlearnError(
          'InvalidArgument',
          ERROR_CODES.InvalidArgument,
          `Expected u32 integer in '${label}' at index ${i}, got ${input[i]}`,
        );
      }
      out[i] = v;
    }
    return out;
  }
  throw new BlearnError(
    'InvalidArgument',
    ERROR_CODES.InvalidArgument,
    `Expected Uint32Array or integer array for '${label}'`,
  );
}

function toUint8Array(input, label) {
  if (typeof input === 'string') return textEncoder.encode(input);
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new BlearnError(
    'InvalidArgument',
    ERROR_CODES.InvalidArgument,
    `Expected string, Uint8Array, or ArrayBuffer for '${label}'`,
  );
}

function toUint64BigInt(value, label) {
  if (typeof value === 'bigint') {
    if (value < 0n || value > 0xFFFF_FFFF_FFFF_FFFFn) {
      throw new BlearnError(
        'InvalidArgument',
        ERROR_CODES.InvalidArgument,
        `'${label}' must be an unsigned 64-bit integer`,
      );
    }
    return value;
  }
  if (typeof value === 'number' && Number.isInteger(value) && value >= 0 && Number.isSafeInteger(value)) {
    return BigInt(value);
  }
  throw new BlearnError(
    'InvalidArgument',
    ERROR_CODES.InvalidArgument,
    `'${label}' must be a non-negative safe integer or BigInt`,
  );
}

function checkU32Arg(value, label) {
  if (!Number.isInteger(value) || value < 0 || value > 0xFFFF_FFFF) {
    throw new BlearnError(
      'InvalidArgument',
      ERROR_CODES.InvalidArgument,
      `'${label}' must be a u32 integer, got ${value}`,
    );
  }
  return value >>> 0;
}

function checkI32Arg(value, label) {
  if (!Number.isInteger(value) || value < -0x8000_0000 || value > 0x7FFF_FFFF) {
    throw new BlearnError(
      'InvalidArgument',
      ERROR_CODES.InvalidArgument,
      `'${label}' must be an i32 integer, got ${value}`,
    );
  }
  return value | 0;
}

function encodeHeadersBlob(headers) {
  if (!headers || headers.length === 0) return new Uint8Array(0);
  const parts = [];
  let total = 0;
  for (let i = 0; i < headers.length; i += 1) {
    const s = String(headers[i]);
    if (s.includes('\0')) {
      throw new BlearnError(
        'InvalidArgument',
        ERROR_CODES.InvalidArgument,
        `Header '${s}' at col ${i} cannot contain NUL bytes`,
      );
    }
    const enc = textEncoder.encode(s);
    parts.push(enc);
    total += enc.byteLength + (i + 1 < headers.length ? 1 : 0);
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (let i = 0; i < parts.length; i += 1) {
    out.set(parts[i], off);
    off += parts[i].byteLength;
    if (i + 1 < parts.length) {
      out[off] = 0;
      off += 1;
    }
  }
  return out;
}

function decodeDatasetMeta(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 20) {
    throw new BlearnError('AbiMismatch', ERROR_CODES.AbiMismatch, 'Truncated dataset metadata payload');
  }
  const handle = dv.getBigUint64(0, true);
  const rows = dv.getUint32(8, true);
  const cols = dv.getUint32(12, true);
  const nHeaders = dv.getUint32(16, true);
  let off = 20;
  const headers = [];
  for (let i = 0; i < nHeaders; i += 1) {
    const len = dv.getUint32(off, true);
    off += 4;
    headers.push(textDecoder.decode(bytes.subarray(off, off + len)));
    off += len;
  }
  return { handle, rows, cols, headers };
}

function decodeCvSummaryAt(bytes, startOff = 0) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = startOff;
  const nSplits = dv.getUint32(off, true); off += 4;
  const nSamples = dv.getUint32(off, true); off += 4;
  const nClasses = dv.getUint32(off, true); off += 4;
  const nGroups = dv.getUint32(off, true); off += 4;
  const nLeakedGroups = dv.getUint32(off, true); off += 4;
  const nSampleLeaked = dv.getUint32(off, true); off += 4;
  const totalLeakedValSamples = u64ToSafeNum(dv.getBigUint64(off, true), 'totalLeakedValSamples'); off += 8;

  const trainCounts = u64ArrayToUint32(dv, off, nSplits, 'trainCounts'); off += nSplits * 8;
  const valCounts = u64ArrayToUint32(dv, off, nSplits, 'valCounts'); off += nSplits * 8;
  const classes = readI64Array(bytes, off, nClasses); off += nClasses * 8;
  const classTotals = u64ArrayToUint32(dv, off, nClasses, 'classTotals'); off += nClasses * 8;
  const foldClassCounts = u64ArrayToUint32(dv, off, nSplits * nClasses, 'foldClassCounts'); off += nSplits * nClasses * 8;
  const leakedGroups = readI64Array(bytes, off, nLeakedGroups); off += nLeakedGroups * 8;
  const leakedValSamplesPerFold = u64ArrayToUint32(dv, off, nSplits, 'leakedValSamplesPerFold'); off += nSplits * 8;
  const sampleIsLeaked = bytes.slice(off, off + nSampleLeaked); off += nSampleLeaked;

  return {
    summary: {
      nSplits,
      nSamples,
      nGroups,
      trainCounts,
      valCounts,
      classes,
      classTotals,
      foldClassCounts,
      leakedGroups,
      leakedValSamplesPerFold,
      totalLeakedValSamples,
      sampleIsLeaked,
    },
    nextOffset: off,
  };
}

/**
 * Compile a WebAssembly.Module from a URL, filesystem path (Node), ArrayBuffer, Uint8Array, or existing Module.
 * @param {string | URL | ArrayBuffer | ArrayBufferView | WebAssembly.Module} wasmSource
 * @returns {Promise<WebAssembly.Module>}
 */
export async function compileWasmModule(wasmSource) {
  if (wasmSource instanceof WebAssembly.Module) {
    return wasmSource;
  }
  if (wasmSource instanceof ArrayBuffer) {
    return WebAssembly.compile(wasmSource);
  }
  if (ArrayBuffer.isView(wasmSource)) {
    return WebAssembly.compile(
      wasmSource.buffer.slice(wasmSource.byteOffset, wasmSource.byteOffset + wasmSource.byteLength),
    );
  }
  if (typeof wasmSource === 'string' || wasmSource instanceof URL) {
    const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
    const asString = wasmSource instanceof URL ? wasmSource.href : wasmSource;
    const isHttp = /^https?:\/\//i.test(asString);
    if (isNode && !isHttp) {
      const { readFile } = await import('node:fs/promises');
      const { fileURLToPath } = await import('node:url');
      const filePath = asString.startsWith('file://') ? fileURLToPath(asString) : asString;
      const buf = await readFile(filePath);
      return WebAssembly.compile(buf);
    }
    const resp = await fetch(asString);
    if (!resp.ok) {
      throw new BlearnError(
        'WorkerError',
        ERROR_CODES.WorkerError,
        `Failed to fetch WASM module from ${asString}: HTTP ${resp.status}`,
      );
    }
    const buf = await resp.arrayBuffer();
    return WebAssembly.compile(buf);
  }
  throw new BlearnError(
    'InvalidArgument',
    ERROR_CODES.InvalidArgument,
    'wasmSource must be a URL, path, ArrayBuffer, Uint8Array, or WebAssembly.Module',
  );
}

/**
 * Synchronous single-thread wrapper around an instantiated freestanding `blearn_wasm` module.
 * Intended to be hosted inside a Web Worker (or used directly in low-level ABI tests).
 */
export class BlearnWasmInstance {
  constructor(instance) {
    this._instance = instance;
    this._exports = instance.exports;
    this._disposed = false;

    if (typeof this._exports.__wasm_call_ctors === 'function') {
      this._exports.__wasm_call_ctors();
    }
    const ver = this._exports.bw_abi_version() >>> 0;
    if (ver !== ABI_VERSION) {
      throw new BlearnError(
        'AbiMismatch',
        ERROR_CODES.AbiMismatch,
        `blearn WASM ABI version mismatch: expected ${ABI_VERSION}, got ${ver}`,
        { expected: ABI_VERSION, actual: ver },
      );
    }
    const ctx = this._exports.bw_ctx_new();
    if (ctx === 0n) {
      throw new BlearnError(
        'HandleTableFull',
        ERROR_CODES.HandleTableFull,
        'Failed to allocate initial WASM context handle',
      );
    }
    this._ctx = ctx;
  }

  /**
   * @param {string | URL | ArrayBuffer | ArrayBufferView | WebAssembly.Module} wasmSource
   * @returns {Promise<BlearnWasmInstance>}
   */
  static async load(wasmSource) {
    const mod = await compileWasmModule(wasmSource);
    const imports = WebAssembly.Module.imports(mod);
    if (imports.length !== 0) {
      throw new BlearnError(
        'AbiMismatch',
        ERROR_CODES.AbiMismatch,
        `Expected freestanding WASM module with 0 host imports, got ${imports.length}`,
        { imports },
      );
    }
    const instance = await WebAssembly.instantiate(mod, {});
    return new BlearnWasmInstance(instance);
  }

  get contextHandle() {
    return this._ctx;
  }

  get exports() {
    return this._exports;
  }

  memoryBytes() {
    return this._exports.memory.buffer.byteLength;
  }

  _assertLive() {
    if (this._disposed) {
      throw new BlearnError('InvalidHandle', ERROR_CODES.InvalidHandle, 'WASM instance has been disposed');
    }
  }

  /**
   * Allocate `byteLen` bytes inside WASM linear memory, checking `blood_alloc === 0`.
   * Never returns 0 for non-zero `byteLen`.
   */
  alloc(byteLen, align = 8) {
    this._assertLive();
    if (byteLen === 0) return 0;
    if (!Number.isInteger(byteLen) || byteLen < 0 || byteLen > 0xFFFF_FFFF) {
      throw new BlearnError(
        'OutOfMemory',
        ERROR_CODES.OutOfMemory,
        `WASM allocation request (${byteLen} bytes) exceeds 32-bit address space`,
        { byteLen },
      );
    }
    const ptr = this._exports.blood_alloc(byteLen >>> 0, align >>> 0) >>> 0;
    if (ptr === 0) {
      throw new BlearnError(
        'OutOfMemory',
        ERROR_CODES.OutOfMemory,
        `WASM blood_alloc(${byteLen}, ${align}) returned 0 (out of linear memory)`,
        { byteLen, align },
      );
    }
    return ptr;
  }

  free(ptr, byteLen) {
    if (ptr !== 0 && byteLen > 0 && !this._disposed) {
      this._exports.blood_free(ptr >>> 0, byteLen >>> 0);
    }
  }

  withAlloc(byteLen, align, fn) {
    const ptr = this.alloc(byteLen, align);
    try {
      return fn(ptr);
    } finally {
      this.free(ptr, byteLen);
    }
  }

  withBytes(bytes, fn) {
    if (bytes.byteLength === 0) return fn(0, 0);
    return this.withAlloc(bytes.byteLength, 1, (ptr) => {
      new Uint8Array(this._exports.memory.buffer, ptr, bytes.byteLength).set(bytes);
      return fn(ptr, bytes.byteLength);
    });
  }

  withF64(arr, fn) {
    if (arr.length === 0) return fn(0, 0);
    return this.withAlloc(arr.byteLength, 8, (ptr) => {
      new Uint8Array(this._exports.memory.buffer, ptr, arr.byteLength).set(
        new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength),
      );
      return fn(ptr, arr.length);
    });
  }

  withI64(arr, fn) {
    if (arr.length === 0) return fn(0, 0);
    return this.withAlloc(arr.byteLength, 8, (ptr) => {
      new Uint8Array(this._exports.memory.buffer, ptr, arr.byteLength).set(
        new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength),
      );
      return fn(ptr, arr.length);
    });
  }

  withU32(arr, fn) {
    if (arr.length === 0) return fn(0, 0);
    return this.withAlloc(arr.byteLength, 4, (ptr) => {
      new Uint8Array(this._exports.memory.buffer, ptr, arr.byteLength).set(
        new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength),
      );
      return fn(ptr, arr.length);
    });
  }

  _readResultBytes() {
    const len = this._exports.bw_result_len(this._ctx) >>> 0;
    if (len === 0) return new Uint8Array(0);
    return this.withAlloc(len, 8, (ptr) => {
      const copied = this._exports.bw_result_copy(this._ctx, ptr, len) >>> 0;
      if (copied !== len) {
        throw new BlearnError(
          'AbiMismatch',
          ERROR_CODES.AbiMismatch,
          `bw_result_copy failed: expected ${len} bytes, got ${copied}`,
        );
      }
      return new Uint8Array(this._exports.memory.buffer, ptr, len).slice();
    });
  }

  _throwErrorStatus(status) {
    const len = this._exports.bw_error_len(this._ctx) >>> 0;
    if (len === 32) {
      const rec = this.withAlloc(32, 8, (ptr) => {
        const copied = this._exports.bw_error_copy(this._ctx, ptr, 32) >>> 0;
        if (copied !== 32) {
          throw new BlearnError(
            'AbiMismatch',
            ERROR_CODES.AbiMismatch,
            `bw_error_copy failed: expected 32 bytes, got ${copied}`,
          );
        }
        return new Uint8Array(this._exports.memory.buffer, ptr, 32).slice();
      });
      const dv = new DataView(rec.buffer, rec.byteOffset, rec.byteLength);
      const code = dv.getUint32(0, true);
      const count = dv.getUint32(4, true);
      const f0 = dv.getBigUint64(8, true);
      const f1 = dv.getBigUint64(16, true);
      const f2 = dv.getBigUint64(24, true);
      throw formatErrorFromRecord(code, count, f0, f1, f2);
    }
    throw formatErrorFromRecord(status >>> 0, 0, 0n, 0n, 0n);
  }

  _checkStatus(status) {
    const code = status >>> 0;
    if (code !== STATUS_OK) {
      this._throwErrorStatus(code);
    }
  }

  ctxStats() {
    this._assertLive();
    this._checkStatus(this._exports.bw_ctx_stats(this._ctx));
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return {
      liveDatasets: u64ToSafeNum(dv.getBigUint64(0, true), 'liveDatasets'),
      lastResultBytes: u64ToSafeNum(dv.getBigUint64(8, true), 'lastResultBytes'),
      memoryBytes: this.memoryBytes(),
    };
  }

  datasetFromCsv(bytesOrText, options = {}) {
    this._assertLive();
    const raw = toUint8Array(bytesOrText, 'csv');
    if (raw.byteLength > LIMITS.MAX_CSV_BYTES) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `CSV size ${raw.byteLength} exceeds WASM safety limit ${LIMITS.MAX_CSV_BYTES}`,
        { limit: LIMITS.MAX_CSV_BYTES, actual: raw.byteLength },
        [BigInt(LIMITS.MAX_CSV_BYTES), BigInt(raw.byteLength)],
      );
    }
    const hasHeader = options.hasHeader !== false;
    const trimWhitespace = options.trimWhitespace !== false;
    const strictQuotes = options.strictQuotes !== false;
    const skipBlankLines = options.skipBlankLines !== false;
    const delimiterStr = options.delimiter ?? ',';
    if (typeof delimiterStr !== 'string' || delimiterStr.length !== 1 || delimiterStr.charCodeAt(0) > 127) {
      throw new BlearnError('BadOption', ERROR_CODES.BadOption, 'delimiter must be a single ASCII character');
    }
    const delim = delimiterStr.charCodeAt(0);
    const flags = (hasHeader ? 1 : 0)
      | (trimWhitespace ? 2 : 0)
      | (strictQuotes ? 4 : 0)
      | (skipBlankLines ? 8 : 0);

    const status = this.withBytes(raw, (ptr, len) =>
      this._exports.bw_dataset_from_csv(this._ctx, ptr, len, flags, delim));
    this._checkStatus(status);
    return decodeDatasetMeta(this._readResultBytes());
  }

  datasetFromMatrix(data, rows, cols, headers = []) {
    this._assertLive();
    const r = checkU32Arg(rows, 'rows');
    const c = checkU32Arg(cols, 'cols');
    const arr = toFloat64Array(data, 'data');
    if (r > LIMITS.MAX_ROWS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Row count ${r} exceeds WASM safety limit ${LIMITS.MAX_ROWS}`,
        { limit: LIMITS.MAX_ROWS, actual: r },
        [BigInt(LIMITS.MAX_ROWS), BigInt(r)],
      );
    }
    if (c > LIMITS.MAX_COLS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Column count ${c} exceeds WASM safety limit ${LIMITS.MAX_COLS}`,
        { limit: LIMITS.MAX_COLS, actual: c },
        [BigInt(LIMITS.MAX_COLS), BigInt(c)],
      );
    }
    if (arr.length > LIMITS.MAX_ELEMENTS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Element count ${arr.length} exceeds WASM safety limit ${LIMITS.MAX_ELEMENTS}`,
        { limit: LIMITS.MAX_ELEMENTS, actual: arr.length },
        [BigInt(LIMITS.MAX_ELEMENTS), BigInt(arr.length)],
      );
    }
    const hdrBlob = encodeHeadersBlob(headers);
    const status = this.withF64(arr, (dPtr, dLen) =>
      this.withBytes(hdrBlob, (hPtr, hLen) =>
        this._exports.bw_dataset_from_matrix(this._ctx, dPtr, dLen, r, c, hPtr, hLen)));
    this._checkStatus(status);
    return decodeDatasetMeta(this._readResultBytes());
  }

  datasetFree(handle) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    this._checkStatus(this._exports.bw_dataset_free(this._ctx, h));
  }

  datasetSetCell(handle, row, col, value) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const r = checkU32Arg(row, 'row');
    const c = checkU32Arg(col, 'col');
    if (typeof value !== 'number') {
      throw new BlearnError('InvalidArgument', ERROR_CODES.InvalidArgument, 'value must be a number');
    }
    this._checkStatus(this._exports.bw_dataset_set_cell(this._ctx, h, r, c, value));
  }

  datasetAddRow(handle, values) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const arr = toFloat64Array(values, 'values');
    if (arr.length > LIMITS.MAX_COLS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Row length ${arr.length} exceeds WASM safety limit ${LIMITS.MAX_COLS}`,
        { limit: LIMITS.MAX_COLS, actual: arr.length },
      );
    }
    const status = this.withF64(arr, (ptr, len) =>
      this._exports.bw_dataset_add_row(this._ctx, h, ptr, len));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return { rows: dv.getUint32(0, true), cols: dv.getUint32(4, true) };
  }

  datasetRemoveRow(handle, row) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const r = checkU32Arg(row, 'row');
    this._checkStatus(this._exports.bw_dataset_remove_row(this._ctx, h, r));
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return { rows: dv.getUint32(0, true), cols: dv.getUint32(4, true) };
  }

  datasetGetColumn(handle, col) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const c = checkU32Arg(col, 'col');
    this._checkStatus(this._exports.bw_dataset_get_col(this._ctx, h, c));
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = dv.getUint32(0, true);
    return readF64Array(bytes, 8, n);
  }

  datasetExtractIntColumn(handle, col) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const c = checkU32Arg(col, 'col');
    this._checkStatus(this._exports.bw_dataset_extract_int_col(this._ctx, h, c));
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = dv.getUint32(0, true);
    return readI64Array(bytes, 8, n);
  }

  datasetColStats(handle, ddof = 0) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const d = checkU32Arg(ddof, 'ddof');
    this._checkStatus(this._exports.bw_dataset_col_stats(this._ctx, h, d));
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const cols = dv.getUint32(0, true);
    const means = readF64Array(bytes, 8, cols);
    const variances = readF64Array(bytes, 8 + cols * 8, cols);
    return { means, variances };
  }

  datasetColSummary(handle, col, options = {}) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const c = checkU32Arg(col, 'col');
    const ddof = checkU32Arg(options.ddof ?? 0, 'ddof');
    const nBins = checkU32Arg(options.nBins ?? 20, 'nBins');
    if (nBins > LIMITS.MAX_HISTOGRAM_BINS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `nBins ${nBins} exceeds WASM safety limit ${LIMITS.MAX_HISTOGRAM_BINS}`,
        { limit: LIMITS.MAX_HISTOGRAM_BINS, actual: nBins },
        [BigInt(LIMITS.MAX_HISTOGRAM_BINS), BigInt(nBins)],
      );
    }
    this._checkStatus(this._exports.bw_dataset_col_summary(this._ctx, h, c, ddof, nBins));
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const count = dv.getUint32(0, true);
    const bins = dv.getUint32(4, true);
    const mean = dv.getFloat64(8, true);
    const variance = dv.getFloat64(16, true);
    const stdDev = dv.getFloat64(24, true);
    const min = dv.getFloat64(32, true);
    const q1 = dv.getFloat64(40, true);
    const median = dv.getFloat64(48, true);
    const q3 = dv.getFloat64(56, true);
    const max = dv.getFloat64(64, true);
    const iqr = dv.getFloat64(72, true);
    const lowerWhisker = dv.getFloat64(80, true);
    const upperWhisker = dv.getFloat64(88, true);
    const nOutliers = dv.getUint32(96, true);
    let off = 104;
    const histCounts = u64ArrayToUint32(dv, off, bins, 'histogram.counts'); off += bins * 8;
    const histEdges = readF64Array(bytes, off, bins + 1); off += (bins + 1) * 8;
    const outlierIndices = u64ArrayToUint32(dv, off, nOutliers, 'boxplot.outlierIndices');
    return {
      count,
      mean,
      variance,
      stdDev,
      boxplot: { min, q1, median, q3, max, iqr, lowerWhisker, upperWhisker, outlierIndices },
      histogram: { counts: histCounts, edges: histEdges },
    };
  }

  datasetCorrelate(handle, colX, colY, options = {}) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const cx = checkU32Arg(colX, 'colX');
    const cy = checkU32Arg(colY, 'colY');
    const includeRanks = options.includeRanks ? 1 : 0;
    this._checkStatus(this._exports.bw_dataset_correlate(this._ctx, h, cx, cy, includeRanks));
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const pearson = dv.getFloat64(0, true);
    const spearman = dv.getFloat64(8, true);
    const nRanks = dv.getUint32(16, true);
    const out = { pearson, spearman };
    if (nRanks > 0) {
      out.ranksX = readF64Array(bytes, 24, nRanks);
      out.ranksY = readF64Array(bytes, 24 + nRanks * 8, nRanks);
    }
    return out;
  }

  datasetCv(handle, options = {}) {
    this._assertLive();
    const h = toUint64BigInt(handle, 'handle');
    const strat = resolveStrategyCode(options.strategy);
    const labelCol = checkI32Arg(options.labelCol ?? -1, 'labelCol');
    const groupCol = checkI32Arg(options.groupCol ?? -1, 'groupCol');
    const nSplits = checkU32Arg(options.nSplits ?? 5, 'nSplits');
    const shuffle = options.shuffle ? 1 : 0;
    const seed = toUint64BigInt(options.seed ?? 0n, 'seed');
    this._checkStatus(
      this._exports.bw_dataset_cv(this._ctx, h, strat, labelCol, groupCol, nSplits, shuffle, seed),
    );
    const bytes = this._readResultBytes();
    const { summary, nextOffset } = decodeCvSummaryAt(bytes, 0);
    const aligned = (nextOffset + 3) & ~3;
    const foldOf = readU32Array(bytes, aligned, summary.nSamples);
    return { ...summary, foldOf };
  }

  describe(xs, options = {}) {
    this._assertLive();
    const arr = toFloat64Array(xs, 'xs');
    const qs = toFloat64Array(options.quantiles ?? [], 'quantiles');
    const ddof = checkU32Arg(options.ddof ?? 0, 'ddof');
    if (arr.length > LIMITS.MAX_ELEMENTS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Input length ${arr.length} exceeds WASM safety limit ${LIMITS.MAX_ELEMENTS}`,
        { limit: LIMITS.MAX_ELEMENTS, actual: arr.length },
      );
    }
    if (qs.length > LIMITS.MAX_QUANTILES) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Quantiles count ${qs.length} exceeds WASM safety limit ${LIMITS.MAX_QUANTILES}`,
        { limit: LIMITS.MAX_QUANTILES, actual: qs.length },
      );
    }
    const status = this.withF64(arr, (xPtr, xLen) =>
      this.withF64(qs, (qPtr, qLen) =>
        this._exports.bw_describe(this._ctx, xPtr, xLen, ddof, qPtr, qLen)));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const mean = dv.getFloat64(0, true);
    const variance = dv.getFloat64(8, true);
    const stdDev = dv.getFloat64(16, true);
    const nq = dv.getUint32(24, true);
    const quantiles = readF64Array(bytes, 32, nq);
    return { mean, variance, stdDev, quantiles };
  }

  histogram(xs, nBins) {
    this._assertLive();
    const arr = toFloat64Array(xs, 'xs');
    const bins = checkU32Arg(nBins, 'nBins');
    if (arr.length > LIMITS.MAX_ELEMENTS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Input length ${arr.length} exceeds WASM safety limit ${LIMITS.MAX_ELEMENTS}`,
        { limit: LIMITS.MAX_ELEMENTS, actual: arr.length },
      );
    }
    if (bins > LIMITS.MAX_HISTOGRAM_BINS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `nBins ${bins} exceeds WASM safety limit ${LIMITS.MAX_HISTOGRAM_BINS}`,
        { limit: LIMITS.MAX_HISTOGRAM_BINS, actual: bins },
        [BigInt(LIMITS.MAX_HISTOGRAM_BINS), BigInt(bins)],
      );
    }
    const status = this.withF64(arr, (ptr, len) =>
      this._exports.bw_histogram(this._ctx, ptr, len, bins));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = dv.getUint32(0, true);
    const counts = u64ArrayToUint32(dv, 8, n, 'histogram.counts');
    const edges = readF64Array(bytes, 8 + n * 8, n + 1);
    return { counts, edges };
  }

  boxplot(xs) {
    this._assertLive();
    const arr = toFloat64Array(xs, 'xs');
    if (arr.length > LIMITS.MAX_ELEMENTS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Input length ${arr.length} exceeds WASM safety limit ${LIMITS.MAX_ELEMENTS}`,
        { limit: LIMITS.MAX_ELEMENTS, actual: arr.length },
      );
    }
    const status = this.withF64(arr, (ptr, len) =>
      this._exports.bw_boxplot(this._ctx, ptr, len));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const min = dv.getFloat64(0, true);
    const q1 = dv.getFloat64(8, true);
    const median = dv.getFloat64(16, true);
    const q3 = dv.getFloat64(24, true);
    const max = dv.getFloat64(32, true);
    const iqr = dv.getFloat64(40, true);
    const lowerWhisker = dv.getFloat64(48, true);
    const upperWhisker = dv.getFloat64(56, true);
    const nOutliers = dv.getUint32(64, true);
    const outlierIndices = u64ArrayToUint32(dv, 72, nOutliers, 'boxplot.outlierIndices');
    return { min, q1, median, q3, max, iqr, lowerWhisker, upperWhisker, outlierIndices };
  }

  pearsonr(x, y) {
    this._assertLive();
    const ax = toFloat64Array(x, 'x');
    const ay = toFloat64Array(y, 'y');
    if (ax.length > LIMITS.MAX_ELEMENTS || ay.length > LIMITS.MAX_ELEMENTS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Input length exceeds WASM safety limit ${LIMITS.MAX_ELEMENTS}`,
        { limit: LIMITS.MAX_ELEMENTS, actual: Math.max(ax.length, ay.length) },
      );
    }
    const status = this.withF64(ax, (xp, xl) =>
      this.withF64(ay, (yp, yl) =>
        this._exports.bw_pearsonr(this._ctx, xp, xl, yp, yl)));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat64(0, true);
  }

  spearmanr(x, y) {
    this._assertLive();
    const ax = toFloat64Array(x, 'x');
    const ay = toFloat64Array(y, 'y');
    if (ax.length > LIMITS.MAX_ELEMENTS || ay.length > LIMITS.MAX_ELEMENTS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Input length exceeds WASM safety limit ${LIMITS.MAX_ELEMENTS}`,
        { limit: LIMITS.MAX_ELEMENTS, actual: Math.max(ax.length, ay.length) },
      );
    }
    const status = this.withF64(ax, (xp, xl) =>
      this.withF64(ay, (yp, yl) =>
        this._exports.bw_spearmanr(this._ctx, xp, xl, yp, yl)));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat64(0, true);
  }

  rankdata(xs) {
    this._assertLive();
    const arr = toFloat64Array(xs, 'xs');
    if (arr.length > LIMITS.MAX_ELEMENTS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Input length ${arr.length} exceeds WASM safety limit ${LIMITS.MAX_ELEMENTS}`,
        { limit: LIMITS.MAX_ELEMENTS, actual: arr.length },
      );
    }
    const status = this.withF64(arr, (ptr, len) =>
      this._exports.bw_rankdata(this._ctx, ptr, len));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = dv.getUint32(0, true);
    return readF64Array(bytes, 8, n);
  }

  splitAssign(options = {}) {
    this._assertLive();
    const strat = resolveStrategyCode(options.strategy);
    const ints = options.values != null ? toBigInt64Array(options.values, 'values') : new BigInt64Array(0);
    const nSamples = checkU32Arg(options.nSamples ?? ints.length, 'nSamples');
    const nSplits = checkU32Arg(options.nSplits ?? 5, 'nSplits');
    const shuffle = options.shuffle ? 1 : 0;
    const seed = toUint64BigInt(options.seed ?? 0n, 'seed');
    const nEff = strat === 0 ? nSamples : ints.length;
    if (nEff > LIMITS.MAX_ROWS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Sample count ${nEff} exceeds WASM safety limit ${LIMITS.MAX_ROWS}`,
        { limit: LIMITS.MAX_ROWS, actual: nEff },
      );
    }
    const status = this.withI64(ints, (ptr, len) =>
      this._exports.bw_split_assign(this._ctx, strat, nSamples, ptr, len, nSplits, shuffle, seed));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const outSplits = dv.getUint32(0, true);
    const outSamples = dv.getUint32(4, true);
    const foldCounts = u64ArrayToUint32(dv, 8, outSplits, 'foldCounts');
    const foldOf = readU32Array(bytes, 8 + outSplits * 8, outSamples);
    return { nSplits: outSplits, nSamples: outSamples, foldCounts, foldOf };
  }

  cvSummary(foldOf, nSplits, options = {}) {
    this._assertLive();
    const folds = toUint32Array(foldOf, 'foldOf');
    const splits = checkU32Arg(nSplits, 'nSplits');
    const hasLabels = options.labels != null;
    const hasGroups = options.groups != null;
    const labels = hasLabels ? toBigInt64Array(options.labels, 'labels') : new BigInt64Array(0);
    const groups = hasGroups ? toBigInt64Array(options.groups, 'groups') : new BigInt64Array(0);
    if (folds.length > LIMITS.MAX_ROWS || labels.length > LIMITS.MAX_ROWS || groups.length > LIMITS.MAX_ROWS) {
      throw new BlearnError(
        'LimitExceeded',
        ERROR_CODES.LimitExceeded,
        `Input length exceeds WASM safety limit ${LIMITS.MAX_ROWS}`,
        { limit: LIMITS.MAX_ROWS, actual: Math.max(folds.length, labels.length, groups.length) },
      );
    }
    const flags = (hasLabels ? 1 : 0) | (hasGroups ? 2 : 0);
    const status = this.withU32(folds, (fp, fl) =>
      this.withI64(labels, (lp, ll) =>
        this.withI64(groups, (gp, gl) =>
          this._exports.bw_cv_summary(this._ctx, fp, fl, splits, flags, lp, ll, gp, gl))));
    this._checkStatus(status);
    const bytes = this._readResultBytes();
    return decodeCvSummaryAt(bytes, 0).summary;
  }

  dispose() {
    if (!this._disposed) {
      this._exports.bw_ctx_free(this._ctx);
      this._disposed = true;
    }
  }
}
