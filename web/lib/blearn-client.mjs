// High-level Web Worker client for `blearn` WASM (works in browsers and Node.js).
//
// Features:
// - Generation-tagged `DatasetHandle`s: restarting or cancelling the worker increments
//   `client.generation` and rejects any older handle with `StaleHandle` (even if the new
//   worker reissues the exact same numeric `std.hot` slot ID).
// - Immediate `cancel()`: rejects all in-flight calls with `Cancelled` (explicitly stating
//   existing datasets must be reloaded), terminates the worker, and starts a fresh one.
// - Automatic trap/crash recovery: any WASM trap (e.g. OOM) or worker crash rejects all
//   pending calls, terminates the dead worker, increments `generation`, and restarts cleanly.
// - `createFrameCoalescer`: limits interactive drag updates to at most one per animation
//   frame and drops out-of-order late responses.

import { BlearnError, ERROR_CODES, LIMITS, ABI_VERSION, CV_STRATEGIES } from './blearn-abi.mjs';

export { BlearnError, ERROR_CODES, LIMITS, ABI_VERSION, CV_STRATEGIES };

const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
const DEFAULT_WORKER_URL = new URL('./blearn-worker.mjs', import.meta.url);

async function createPlatformWorker(workerUrl) {
  if (isNode) {
    const { Worker } = await import('node:worker_threads');
    return { kind: 'node', raw: new Worker(workerUrl) };
  }
  return { kind: 'browser', raw: new Worker(workerUrl, { type: 'module' }) };
}

function normalizeWasmSource(source) {
  if (source instanceof ArrayBuffer) {
    return { kind: 'bytes', bytes: new Uint8Array(source).slice() };
  }
  if (ArrayBuffer.isView(source)) {
    return {
      kind: 'bytes',
      bytes: new Uint8Array(source.buffer, source.byteOffset, source.byteLength).slice(),
    };
  }
  if (source instanceof URL) {
    return { kind: 'url', url: source.href };
  }
  if (typeof source === 'string') {
    if (!isNode && typeof location !== 'undefined') {
      return { kind: 'url', url: new URL(source, location.href).href };
    }
    return { kind: 'url', url: source };
  }
  throw new BlearnError(
    'InvalidArgument',
    ERROR_CODES.InvalidArgument,
    'wasmSource must be a URL, path, ArrayBuffer, or TypedArray',
  );
}

function sourcePayloadForInit(normalized) {
  if (normalized.kind === 'bytes') {
    // Copy so the client retains the bytes for future worker restarts.
    const copy = normalized.bytes.slice();
    return { wasmSource: copy.buffer, transfers: [copy.buffer] };
  }
  return { wasmSource: normalized.url, transfers: [] };
}

/**
 * Resident dataset handle scoped to a specific `BlearnClient` worker generation.
 */
export class DatasetHandle {
  /**
   * @param {BlearnClient} client
   * @param {bigint} id
   * @param {number} generation
   * @param {number} rows
   * @param {number} cols
   * @param {string[]} headers
   */
  constructor(client, id, generation, rows, cols, headers) {
    this._client = client;
    this._id = id;
    this._generation = generation;
    this._rows = rows;
    this._cols = cols;
    this._headers = Object.freeze(headers.slice());
    this._destroyed = false;
  }

  get id() { return this._id; }
  get generation() { return this._generation; }
  get rows() { return this._rows; }
  get cols() { return this._cols; }
  get headers() { return this._headers; }
  get destroyed() { return this._destroyed; }

  _assertValid() {
    if (this._destroyed) {
      throw new BlearnError(
        'InvalidHandle',
        ERROR_CODES.InvalidHandle,
        `Dataset handle ${this._id} has already been freed`,
        { handle: this._id },
      );
    }
    if (this._client.disposed) {
      throw new BlearnError(
        'Cancelled',
        ERROR_CODES.Cancelled,
        'BlearnClient has been disposed',
        { handle: this._id },
      );
    }
    const curGen = this._client.generation;
    if (this._generation !== curGen) {
      throw new BlearnError(
        'StaleHandle',
        ERROR_CODES.StaleHandle,
        `Dataset handle ${this._id} belongs to worker generation ${this._generation}, but current worker is generation ${curGen}; reload the dataset`,
        { handle: this._id, handleGeneration: this._generation, currentGeneration: curGen },
      );
    }
  }

  async setCell(row, col, value) {
    this._assertValid();
    await this._client._callForGeneration(this._generation, 'datasetSetCell', [this._id, row, col, value]);
  }

  async addRow(values) {
    this._assertValid();
    const dims = await this._client._callForGeneration(this._generation, 'datasetAddRow', [this._id, values]);
    this._rows = dims.rows;
    this._cols = dims.cols;
    return dims;
  }

  async removeRow(row) {
    this._assertValid();
    const dims = await this._client._callForGeneration(this._generation, 'datasetRemoveRow', [this._id, row]);
    this._rows = dims.rows;
    this._cols = dims.cols;
    return dims;
  }

  async getColumn(col) {
    this._assertValid();
    return this._client._callForGeneration(this._generation, 'datasetGetColumn', [this._id, col]);
  }

  async extractIntColumn(col) {
    this._assertValid();
    return this._client._callForGeneration(this._generation, 'datasetExtractIntColumn', [this._id, col]);
  }

  async colStats(ddof = 0) {
    this._assertValid();
    return this._client._callForGeneration(this._generation, 'datasetColStats', [this._id, ddof]);
  }

  async colSummary(col, options = {}) {
    this._assertValid();
    return this._client._callForGeneration(this._generation, 'datasetColSummary', [this._id, col, options]);
  }

  async correlate(colX, colY, options = {}) {
    this._assertValid();
    return this._client._callForGeneration(this._generation, 'datasetCorrelate', [this._id, colX, colY, options]);
  }

  async cv(options) {
    this._assertValid();
    return this._client._callForGeneration(this._generation, 'datasetCv', [this._id, options]);
  }

  async destroy() {
    this._assertValid();
    this._destroyed = true;
    await this._client._callForGeneration(this._generation, 'datasetFree', [this._id]);
  }
}

/**
 * Worker-backed asynchronous client for `blearn` WASM.
 */
export class BlearnClient {
  constructor(normalizedSource, workerUrl) {
    this._wasmSource = normalizedSource;
    this._workerUrl = workerUrl;
    this._generation = 0;
    this._nextReqId = 1;
    this._worker = null;
    this._workerReady = false;
    this._detachListeners = null;
    this._pending = new Map();
    this._readyPromise = null;
    this._disposed = false;
  }

  /**
   * Create and initialize a worker-backed `BlearnClient`.
   * @param {string | URL | ArrayBuffer | ArrayBufferView} wasmSource
   * @param {{ workerUrl?: string | URL }} [options]
   * @returns {Promise<BlearnClient>}
   */
  static async create(wasmSource, options = {}) {
    const normalized = normalizeWasmSource(wasmSource);
    const workerUrl = options.workerUrl ? new URL(options.workerUrl, import.meta.url) : DEFAULT_WORKER_URL;
    const client = new BlearnClient(normalized, workerUrl);
    await client._startFreshWorker();
    return client;
  }

  get generation() { return this._generation; }
  get disposed() { return this._disposed; }

  _assertNotDisposed() {
    if (this._disposed) {
      throw new BlearnError('Cancelled', ERROR_CODES.Cancelled, 'BlearnClient has been disposed');
    }
  }

  _rejectAllPending(err, excludeId = null) {
    for (const [id, entry] of this._pending.entries()) {
      if (id === excludeId) continue;
      this._pending.delete(id);
      entry.reject(err);
    }
  }

  _terminateCurrentWorker() {
    this._workerReady = false;
    if (this._detachListeners) {
      this._detachListeners();
      this._detachListeners = null;
    }
    const w = this._worker;
    this._worker = null;
    if (w) {
      try {
        void w.raw.terminate();
      } catch {
        // Ignore termination errors on an already-exited worker.
      }
    }
  }

  _startFreshWorker() {
    this._terminateCurrentWorker();
    const gen = this._generation + 1;
    this._generation = gen;

    const ready = (async () => {
      const worker = await createPlatformWorker(this._workerUrl);
      if (this._disposed || this._generation !== gen) {
        try { void worker.raw.terminate(); } catch { /* ignore */ }
        throw new BlearnError(
          'Cancelled',
          ERROR_CODES.Cancelled,
          'Worker startup superseded by cancellation or disposal',
        );
      }
      this._worker = worker;

      const onMessage = (msg) => {
        if (this._generation !== gen) return;
        this._handleWorkerMessage(gen, msg);
      };
      const onCrash = (rawErr) => {
        if (this._generation !== gen || this._disposed) return;
        const detail = rawErr instanceof Error ? rawErr.message : String(rawErr?.message ?? rawErr ?? 'Worker crashed');
        const crashErr = new BlearnError(
          'WasmTrap',
          ERROR_CODES.WasmTrap,
          `WASM worker crashed (${detail}); worker restarted and existing datasets must be reloaded`,
          { rawMessage: detail },
        );
        this._handleFatalWorkerFailure(gen, crashErr);
      };
      const onExit = (code) => {
        if (this._generation !== gen || this._disposed) return;
        const exitErr = new BlearnError(
          'WorkerError',
          ERROR_CODES.WorkerError,
          `WASM worker exited unexpectedly (code ${code}); worker restarted and existing datasets must be reloaded`,
          { exitCode: code },
        );
        this._handleFatalWorkerFailure(gen, exitErr);
      };

      if (worker.kind === 'node') {
        worker.raw.on('message', onMessage);
        worker.raw.on('error', onCrash);
        worker.raw.on('exit', onExit);
        this._detachListeners = () => {
          worker.raw.off('message', onMessage);
          worker.raw.off('error', onCrash);
          worker.raw.off('exit', onExit);
        };
      } else {
        const msgListener = (ev) => onMessage(ev.data);
        const errListener = (ev) => {
          if (typeof ev.preventDefault === 'function') ev.preventDefault();
          onCrash(ev);
        };
        worker.raw.addEventListener('message', msgListener);
        worker.raw.addEventListener('error', errListener);
        worker.raw.addEventListener('messageerror', errListener);
        this._detachListeners = () => {
          worker.raw.removeEventListener('message', msgListener);
          worker.raw.removeEventListener('error', errListener);
          worker.raw.removeEventListener('messageerror', errListener);
        };
      }

      const initId = this._nextReqId++;
      const { wasmSource, transfers } = sourcePayloadForInit(this._wasmSource);
      await new Promise((resolve, reject) => {
        this._pending.set(initId, { resolve, reject, gen, isInit: true });
        if (transfers.length > 0) {
          worker.raw.postMessage({ type: 'init', id: initId, wasmSource }, transfers);
        } else {
          worker.raw.postMessage({ type: 'init', id: initId, wasmSource });
        }
      });
      if (this._generation === gen && !this._disposed) {
        this._workerReady = true;
      }
    })();

    // Prevent unhandled rejection noise if the worker fails during background auto-restart.
    ready.catch(() => {});
    this._readyPromise = ready;
    return ready;
  }

  _handleWorkerMessage(gen, msg) {
    if (!msg || typeof msg !== 'object' || msg.type !== 'reply') return;
    const entry = this._pending.get(msg.id);
    if (entry) {
      this._pending.delete(msg.id);
    }
    if (msg.ok) {
      if (entry) entry.resolve(msg.result);
      return;
    }

    const err = BlearnError.fromJSON(msg.error);
    if (msg.fatal) {
      if (entry) entry.reject(err);
      if (entry?.isInit) {
        // Do not loop-restart if the WASM binary itself failed to load/initialize.
        this._rejectAllPending(err);
        this._terminateCurrentWorker();
      } else {
        this._handleFatalWorkerFailure(gen, err);
      }
    } else if (entry) {
      entry.reject(err);
    }
  }

  _handleFatalWorkerFailure(gen, err) {
    if (this._generation !== gen) return;
    const wasReady = this._workerReady;
    this._rejectAllPending(err);
    if (!this._disposed && wasReady) {
      void this._startFreshWorker();
    } else {
      this._terminateCurrentWorker();
    }
  }

  _postCall(gen, method, args) {
    const worker = this._worker;
    if (!worker || this._generation !== gen) {
      throw new BlearnError('WorkerError', ERROR_CODES.WorkerError, 'Worker unavailable');
    }
    const id = this._nextReqId++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject, gen });
      worker.raw.postMessage({ type: 'call', id, method, args });
    });
  }

  async _call(method, args = []) {
    this._assertNotDisposed();
    if (!this._workerReady) {
      await this._readyPromise;
      this._assertNotDisposed();
    }
    return this._postCall(this._generation, method, args);
  }

  async _callForGeneration(expectedGen, method, args = []) {
    this._assertNotDisposed();
    if (this._generation !== expectedGen) {
      throw new BlearnError(
        'StaleHandle',
        ERROR_CODES.StaleHandle,
        `Handle belongs to worker generation ${expectedGen}, but current worker is generation ${this._generation}; reload the dataset`,
        { handleGeneration: expectedGen, currentGeneration: this._generation },
      );
    }
    if (!this._workerReady) {
      await this._readyPromise;
      this._assertNotDisposed();
      if (this._generation !== expectedGen) {
        throw new BlearnError(
          'StaleHandle',
          ERROR_CODES.StaleHandle,
          `Handle belongs to worker generation ${expectedGen}, but current worker is generation ${this._generation}; reload the dataset`,
          { handleGeneration: expectedGen, currentGeneration: this._generation },
        );
      }
    }
    return this._postCall(expectedGen, method, args);
  }

  /**
   * Immediately cancel all in-flight operations, terminate the worker, increment `generation`,
   * and start a clean replacement worker. All existing `DatasetHandle`s become stale and must be reloaded.
   */
  async cancel() {
    this._assertNotDisposed();
    const cancelErr = new BlearnError(
      'Cancelled',
      ERROR_CODES.Cancelled,
      'Operation cancelled; worker restarted and existing datasets must be reloaded',
    );
    this._rejectAllPending(cancelErr);
    await this._startFreshWorker();
  }

  /**
   * Permanently terminate the worker and reject any pending calls.
   */
  async dispose() {
    if (this._disposed) return;
    this._disposed = true;
    const err = new BlearnError('Cancelled', ERROR_CODES.Cancelled, 'BlearnClient disposed');
    this._rejectAllPending(err);
    this._generation += 1;
    this._terminateCurrentWorker();
  }

  async stats() {
    const res = await this._call('ctxStats', []);
    return { ...res, generation: this._generation };
  }

  async loadCsv(bytesOrText, options = {}) {
    this._assertNotDisposed();
    if (!this._workerReady) {
      await this._readyPromise;
      this._assertNotDisposed();
    }
    const gen = this._generation;
    const meta = await this._postCall(gen, 'datasetFromCsv', [bytesOrText, options]);
    return new DatasetHandle(this, meta.handle, gen, meta.rows, meta.cols, meta.headers);
  }

  async loadMatrix(data, rows, cols, headers = []) {
    this._assertNotDisposed();
    if (!this._workerReady) {
      await this._readyPromise;
      this._assertNotDisposed();
    }
    const gen = this._generation;
    const meta = await this._postCall(gen, 'datasetFromMatrix', [data, rows, cols, headers]);
    return new DatasetHandle(this, meta.handle, gen, meta.rows, meta.cols, meta.headers);
  }

  async describe(xs, options = {}) {
    return this._call('describe', [xs, options]);
  }

  async histogram(xs, nBins) {
    return this._call('histogram', [xs, nBins]);
  }

  async boxplot(xs) {
    return this._call('boxplot', [xs]);
  }

  async pearsonr(x, y) {
    return this._call('pearsonr', [x, y]);
  }

  async spearmanr(x, y) {
    return this._call('spearmanr', [x, y]);
  }

  async rankdata(xs) {
    return this._call('rankdata', [xs]);
  }

  async splitAssign(options) {
    return this._call('splitAssign', [options]);
  }

  async cvSummary(foldOf, nSplits, options = {}) {
    return this._call('cvSummary', [foldOf, nSplits, options]);
  }
}

function defaultScheduleFrame(cb) {
  if (typeof requestAnimationFrame === 'function') {
    const id = requestAnimationFrame(() => cb());
    return () => cancelAnimationFrame(id);
  }
  const id = setTimeout(cb, 16);
  return () => clearTimeout(id);
}

/**
 * Coalesce rapid interactive updates (e.g., dragging a scatter point or slider) so at most
 * one computation is dispatched per animation frame, and any late/out-of-order results are dropped.
 *
 * @template TPayload, TResult
 * @param {(payload: TPayload) => Promise<TResult>} run
 * @param {{
 *   onResult?: (result: TResult, payload: TPayload) => void,
 *   onError?: (err: unknown, payload: TPayload) => void,
 *   scheduleFrame?: (cb: () => void) => (() => void),
 * }} [options]
 */
export function createFrameCoalescer(run, options = {}) {
  const scheduleFrame = options.scheduleFrame ?? defaultScheduleFrame;
  const onResult = options.onResult ?? (() => {});
  const onError = options.onError ?? (() => {});

  let hasPending = false;
  let latestPayload;
  let cancelFrame = null;
  let latestSeq = 0;

  let scheduledCount = 0;
  let dispatchedCount = 0;
  let appliedCount = 0;
  let droppedStaleCount = 0;

  function flush() {
    cancelFrame = null;
    if (!hasPending) return;
    hasPending = false;
    const payload = latestPayload;
    const seq = ++latestSeq;
    dispatchedCount += 1;

    let promise;
    try {
      promise = Promise.resolve(run(payload));
    } catch (err) {
      promise = Promise.reject(err);
    }

    promise.then(
      (res) => {
        if (seq !== latestSeq) {
          droppedStaleCount += 1;
          return;
        }
        appliedCount += 1;
        onResult(res, payload);
      },
      (err) => {
        if (seq !== latestSeq) {
          droppedStaleCount += 1;
          return;
        }
        onError(err, payload);
      },
    );
  }

  return {
    schedule(payload) {
      scheduledCount += 1;
      latestPayload = payload;
      hasPending = true;
      if (!cancelFrame) {
        cancelFrame = scheduleFrame(flush);
      }
    },
    cancel() {
      hasPending = false;
      latestSeq += 1;
      if (cancelFrame) {
        cancelFrame();
        cancelFrame = null;
      }
    },
    stats() {
      return { scheduledCount, dispatchedCount, appliedCount, droppedStaleCount };
    },
  };
}
