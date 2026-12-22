// Every large file goes through here: several at a time, asked for again when a download freezes, and straight from where the public site keeps its models.
import { dated } from './dated.js?v=1';
const STORE = 'https://inside-models.leon-hesthaug.workers.dev/', local = ['localhost', '127.0.0.1'].includes(location.hostname), QUIET = 6000, TRIES = 5, AT_ONCE = 6;
const place = (link, url = dated(link)) => (!local && url.startsWith('assets/') && /\.bin($|\?)/.test(url) ? STORE + url : url);
async function once(url, seen) {
  const c = new AbortController(); let t; const alive = () => { clearTimeout(t); t = setTimeout(() => c.abort(), QUIET); }; alive();
  try {
    const r = await fetch(place(url), { signal: c.signal }); if (!r.ok) throw Object.assign(new Error(`${url} ${r.status}`), { final: r.status < 500 });
    const size = +r.headers.get('Content-Length'), from = r.body.getReader(); let all = new Uint8Array(size || 1 << 20), got = 0;
    for (;;) { alive(); const { done, value } = await from.read(); if (done) break; if (got + value.length > all.length) { const more = new Uint8Array(Math.max(all.length * 2, got + value.length)); more.set(all.subarray(0, got)); all = more; } all.set(value, got); got += value.length; if (size) seen?.(Math.min(1, got / size)); }
    return got === all.length ? all.buffer : all.buffer.slice(0, got);
  } finally { clearTimeout(t); }
}
export async function file(url, seen) { for (let n = 1; ; n++) try { return await once(url, seen); } catch (e) { if (e.final || n === TRIES) throw e; await new Promise((ok) => setTimeout(ok, 300)); } }
// n bytes of a file from byte at on, without the rest of it (asked for again when it fails)
export async function piece(url, at, n) { for (let k = 1; ; k++) try { const r = await fetch(place(url), { headers: { Range: `bytes=${at}-${at + n - 1}` } }); if (!r.ok) throw Object.assign(new Error(`${url} ${r.status}`), { final: r.status < 500 }); const b = await r.arrayBuffer(); return r.status === 206 ? b : b.slice(at, at + n); } catch (e) { if (e.final || k === TRIES) throw e; await new Promise((ok) => setTimeout(ok, 300)); } }
// use(buffer, i) is called for each as it arrives; progress goes from 0 to 1
export async function files(list, use, progress = () => {}) {
  const part = new Float32Array(list.length); let next = 0; const tell = () => progress(part.reduce((a, b) => a + b, 0) / list.length);
  await Promise.all(Array.from({ length: AT_ONCE }, async () => { while (next < list.length) { const i = next++, d = await file(list[i], (v) => { part[i] = v * .98; tell(); }); await use(d, i); part[i] = 1; tell(); } }));
}
// 8-bit weights (tools/pack8.py) back to the 16-bit file they were made from
const f = new Float32Array(1), u = new Uint32Array(f.buffer), half = (v) => { f[0] = v; const s = (u[0] >>> 16) & 0x8000, e = ((u[0] >>> 23) & 255) - 112, m = u[0] & 0x7fffff; if (e <= 0) return s | (e < -10 ? 0 : ((m | 0x800000) >> (14 - e))); return s | ((e << 10) + ((m + 0x1000) >> 13)); }, whole = (h) => { const e = (h >> 10) & 31, m = h & 1023, g = h & 32768 ? -1 : 1; return e === 0 ? g * m * 2 ** -24 : g * (1 + m / 1024) * 2 ** (e - 15); };
export function unpack(b, G = 64) {
  const n = new Uint32Array(b, 0, 1)[0], head = new Uint32Array(b, 4, n * 2), parts = Array.from({ length: n }, (_, i) => [head[i * 2], head[i * 2 + 1]]); let total = 0, ns = 0, nk = 0; for (const [r, c] of parts) { total += r * Math.max(c, 1); if (c) ns += r * Math.ceil(c / G); else nk += r; }
  const at0 = 4 + n * 8, scales = new Uint16Array(b, at0, ns), kept = new Uint16Array(b, at0 + ns * 2, nk), small = new Int8Array(b, at0 + (ns + nk) * 2), out = new Uint16Array(total), fast = globalThis.Float16Array ? new Float16Array(out.buffer) : null; let o = 0, s = 0, k = 0, q = 0;
  for (const [r, c] of parts) { if (!c) { out.set(kept.subarray(k, k + r), o); k += r; o += r; continue; }
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j += G) { const v = whole(scales[s++]), end = o + Math.min(G, c - j); if (fast) while (o < end) fast[o++] = small[q++] * v; else while (o < end) out[o++] = half(small[q++] * v); } }
  return out.buffer;
}
// a model packed in n files, as one long row of 16-bit numbers
export async function numbers(base, n, progress) {
  const got = []; await files(Array.from({ length: n }, (_, i) => `${base}p${String(i).padStart(2, '0')}.q.bin`), (d, i) => { got[i] = new Uint16Array(unpack(d)); }, progress);
  const all = new Uint16Array(got.reduce((a, g) => a + g.length, 0)); let at = 0; for (const g of got) { all.set(g, at); at += g.length; } return all;
}
