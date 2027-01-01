// Universal Worker host for `blearn` WASM (supports both browser Web Workers and Node worker_threads).
//
// All numeric computation runs on this background thread so the UI main thread never blocks.
// Any WebAssembly.RuntimeError (including wasm32 linear-memory OOM traps) is reported with
// `fatal: true` so `BlearnClient` rejects all pending calls and restarts the worker cleanly.

import { BlearnWasmInstance, BlearnError, ERROR_CODES } from './blearn-abi.mjs';

const ALLOWED_METHODS = new Set([
  'ctxStats',
  'datasetFromCsv',
  'datasetFromMatrix',
  'datasetFree',
  'datasetSetCell',
  'datasetAddRow',
  'datasetRemoveRow',
  'datasetGetColumn',
  'datasetExtractIntColumn',
  'datasetColStats',
  'datasetColSummary',
  'datasetCorrelate',
  'datasetCv',
  'describe',
  'histogram',
  'boxplot',
  'pearsonr',
  'spearmanr',
  'rankdata',
  'splitAssign',
  'cvSummary',
]);

/** @type {BlearnWasmInstance | null} */
let wasm = null;

function collectTransferables(value, out = [], seen = new Set()) {
  if (!value || typeof value !== 'object') return out;
  if (ArrayBuffer.isView(value)) {
    const buf = value.buffer;
    if (buf instanceof ArrayBuffer && !seen.has(buf)) {
      seen.add(buf);
      out.push(buf);
    }
    return out;
  }
  if (value instanceof ArrayBuffer) {
    if (!seen.has(value)) {
      seen.add(value);
      out.push(value);
    }
    return out;
  }
  for (const v of Object.values(value)) {
    collectTransferables(v, out, seen);
  }
  return out;
}

function classifyError(err) {
  if (err instanceof BlearnError) {
    return { error: err, fatal: false };
  }
  if (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) {
    const rawMsg = err.message || 'WebAssembly runtime trap';
    const berr = new BlearnError(
      'WasmTrap',
      ERROR_CODES.WasmTrap,
      `WebAssembly trapped (${rawMsg}); worker restarted and existing datasets must be reloaded`,
      { rawMessage: rawMsg },
    );
    return { error: berr, fatal: true };
  }
  const msg = err instanceof Error ? err.message : String(err);
  const berr = new BlearnError('WorkerError', ERROR_CODES.WorkerError, msg);
  return { error: berr, fatal: true };
}

async function handleMessage(msg, send) {
  if (!msg || typeof msg !== 'object') return;
  const { id, type } = msg;

  if (type === 'init') {
    try {
      wasm = await BlearnWasmInstance.load(msg.wasmSource);
      send({ type: 'reply', id, ok: true, result: { memoryBytes: wasm.memoryBytes() } });
    } catch (err) {
      const { error } = classifyError(err);
      send({ type: 'reply', id, ok: false, error: error.toJSON(), fatal: true });
    }
    return;
  }

  if (type === 'call') {
    if (!wasm) {
      const err = new BlearnError('WorkerError', ERROR_CODES.WorkerError, 'WASM worker not initialized');
      send({ type: 'reply', id, ok: false, error: err.toJSON(), fatal: true });
      return;
    }
    const { method, args } = msg;
    if (!ALLOWED_METHODS.has(method)) {
      const err = new BlearnError('BadOption', ERROR_CODES.BadOption, `Unknown worker method: ${String(method)}`);
      send({ type: 'reply', id, ok: false, error: err.toJSON(), fatal: false });
      return;
    }
    try {
      const result = wasm[method](...(args ?? []));
      const transfers = collectTransferables(result);
      send({ type: 'reply', id, ok: true, result }, transfers);
    } catch (err) {
      const { error, fatal } = classifyError(err);
      if (fatal) {
        // Poison local reference so no further calls execute on a trapped WASM instance.
        wasm = null;
      }
      send({ type: 'reply', id, ok: false, error: error.toJSON(), fatal });
    }
  }
}

async function startWorkerLoop() {
  const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
  if (isNode) {
    const { parentPort } = await import('node:worker_threads');
    if (!parentPort) {
      throw new Error('blearn-worker.mjs must be launched inside a worker thread');
    }
    const send = (payload, transfers) => {
      if (transfers && transfers.length > 0) {
        parentPort.postMessage(payload, transfers);
      } else {
        parentPort.postMessage(payload);
      }
    };
    parentPort.on('message', (data) => {
      void handleMessage(data, send);
    });
  } else {
    const send = (payload, transfers) => {
      if (transfers && transfers.length > 0) {
        self.postMessage(payload, transfers);
      } else {
        self.postMessage(payload);
      }
    };
    self.addEventListener('message', (ev) => {
      void handleMessage(ev.data, send);
    });
  }
}

void startWorkerLoop();
