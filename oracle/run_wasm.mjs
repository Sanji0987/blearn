// node run_wasm.mjs lib.wasm cases.bin out.bin : replay every case, one f64 count followed by the values
import { readFileSync, writeFileSync } from 'node:fs';
const [, , lib, inp, outp] = process.argv;
const mod = await WebAssembly.compile(readFileSync(lib));
if (WebAssembly.Module.imports(mod).length) throw new Error('module has host imports');
const e = (await WebAssembly.instantiate(mod, {})).exports; e.__wasm_call_ctors?.();
const raw = readFileSync(inp), d = new Float64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
const CAP = 1 << 16, chunks = []; let i = 0;
const put = (a) => { if (!a.length) return [8, 0]; const p = e.blood_alloc(a.length * 8, 8) >>> 0; new Float64Array(e.memory.buffer, p, a.length).set(a); return [p, a.length]; };
while (i < d.length) {
  const [op, p1, p2, la, lb, lc] = d.subarray(i, i + 6); i += 6;
  const bufs = [la, lb, lc].map((l) => { const s = d.subarray(i, i + l); i += l; return put(s); });
  const o = e.blood_alloc(CAP * 8, 8) >>> 0;
  const rawN = e.bp_run(op, p1, p2, ...bufs.flat(), o, CAP) >>> 0;
  if (rawN >= 0xFFFFFF00) {
    const code = rawN - 0xFFFFFF00;
    const ev = new Float64Array(e.memory.buffer, o, 4);
    const nf = ev[0] | 0;
    chunks.push(Float64Array.of(-code, nf), ev.slice(1, 1 + nf));
  } else {
    const n = rawN > CAP ? 0 : rawN;
    chunks.push(Float64Array.of(n), new Float64Array(e.memory.buffer, o, n).slice());
  }
  e.blood_free(o, CAP * 8); for (const [p, l] of bufs) if (l) e.blood_free(p, l * 8);
}
writeFileSync(outp, Buffer.concat(chunks.map((c) => Buffer.from(c.buffer, c.byteOffset, c.byteLength))));
