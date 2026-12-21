// A saved run of a large model: what every dot showed for the ready photos and words, so the page works without downloading the model.
// Made by tools/saved_make.html. An engine here has the same shape as the real one, but it only hands out what was saved: js/network.js reads levels instead of raw numbers.
import { $, button } from './stage.js?v=18';
export const live = new URLSearchParams(location.search).has('live');
// the way over to the real model, with its size on it
export function offer(size, why = 'Downloads the model, so you can use your own photos and words') { const d = document.createElement('div'); d.className = 'net chips'; $('#about').after(d); button(`Run it live · ${size}`, d, () => { try { sessionStorage.setItem('load ' + location.pathname, 1); } catch {} location.search = '?live'; }).title = why; }
// what tools/saved_make.html needs from a page, on this computer only
export const expose = (o) => { if (location.hostname === 'localhost') window.inside = o; };

// a file is fetched once, asked for early or not, and handed over once
const waiting = new Map(), get = async (url, seen) => { const r = await fetch(url); if (!r.ok) throw new Error(url); const all = +r.headers.get('Content-Length'), parts = []; let got = 0; for (const d = r.body.getReader(); ;) { const { done, value } = await d.read(); if (done) break; parts.push(value); got += value.length; seen?.(all ? got / all : 0); } return new Blob(parts); };
export const early = (url, seen) => { if (!waiting.has(url)) { const p = get(url, seen); p.catch(() => waiting.delete(url)); waiting.set(url, p); } return waiting.get(url); };
export const take = async (url) => { const p = early(url); try { return await p; } finally { waiting.delete(url); } };
// unpacks a file straight into places: [buffer of the graphics card, bytes, from] or [array of bytes]. Stops when old() says something newer was chosen
export async function pour(device, blob, places, old = () => false) { const d = blob.stream().pipeThrough(new DecompressionStream('gzip')).getReader(), box = new Uint8Array(1 << 22); let k = 0, at = 0, n = 0; const size = ([b, s]) => (b instanceof Uint8Array ? b.length : s), out = () => { const [b, , from = 0] = places[k]; if (b instanceof Uint8Array) b.set(box.subarray(0, n), at); else device.queue.writeBuffer(b, from + at, box, 0, n); at += n; n = 0; if (at === size(places[k])) { k++; at = 0; } };
  for (;;) { const { done, value } = await d.read(); if (old()) { d.cancel(); return false; } if (done) break; for (let i = 0; i < value.length;) { const c = Math.min(value.length - i, box.length - n, size(places[k]) - at - n); box.set(value.subarray(i, i + c), n); n += c; i += c; if (n === box.length || at + n === size(places[k])) out(); } } if (k !== places.length) throw new Error('a saved file is short'); return true; }
export const halves = (b, from = 0, n) => { const u = new Uint16Array(b, from, n), o = new Float32Array(u.length); for (let i = 0; i < u.length; i++) { const h = u[i], e = (h >> 10) & 31, m = h & 1023, g = h & 32768 ? -1 : 1; o[i] = e === 0 ? g * m * 2 ** -24 : g * (1 + m / 1024) * 2 ** (e - 15); } return o; };
// rows of numbers kept as one byte each, with a size per row in front
export const rowsOf = (b, from, rows, wide) => { const size = new Float32Array(b, from, rows), v = new Int8Array(b, from + rows * 4, rows * wide), o = new Float32Array(rows * wide); for (let r = 0; r < rows; r++) for (let k = 0; k < wide; k++) o[r * wide + k] = v[r * wide + k] * size[r]; return o; };

// one network. For each block: a level per neuron and patch, and one per head, place looked at and patch; each with one more for when no patch is chosen
// a clip has several moments. There the one more is per moment, and a patch's looks are kept for its own moment only, in files of their own (detail)
export function savedNet(device, kind, K, { slot, tail = 0 } = {}) {
  const S = GPUBufferUsage, buf = (n) => device.createBuffer({ size: n, usage: S.STORAGE | S.COPY_DST | S.COPY_SRC }), { P, M, HEADS, BLOCKS } = K, MO = K.time ? K.T / P : 1, each = () => Array.from({ length: BLOCKS }), n = (P * MO + MO) * M, h = HEADS * P * (MO > 1 ? MO : P + 1), one = HEADS * P * P, acts = each().map(() => buf(n)), probs = each().map(() => buf(h)), detail = MO > 1 ? each().map(() => buf(4 + one)) : null, fin = buf(P * MO * 12), none = () => {}; let job = 0;
  const E = { saved: true, slot, device, kind, K, buf, acts, probs, detail, fin, last: 0, embedPass: none, blockPass: none, finalPass: none, tail: null,
    bind: (p, o) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: Object.entries(o).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) }),
    run(pass, steps) { for (const [p, g, x, y = 1] of steps) { pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(x, y); } },
    async read(b, bytes = b.size, from = 0) { const r = device.createBuffer({ size: bytes, usage: S.MAP_READ | S.COPY_DST }), e = device.createCommandEncoder(); e.copyBufferToBuffer(b, from, r, 0, bytes); device.queue.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); const d = r.getMappedRange().slice(0); r.destroy(); return d; },
    // true when it is in place, false when something newer was asked for meanwhile. What follows the levels ends up in tail
    async load(url) { const id = ++job, old = () => id !== job, blob = await take(url); if (old()) return false; const more = new Uint8Array(tail); if (!await pour(device, blob, [...acts.flatMap((a, l) => [[a, n], [probs[l], h]]), [fin, P * MO * 12], ...(tail ? [[more]] : [])], old)) return false; E.tail = more.buffer; return true; },
    forget() { detail?.forEach((b) => device.queue.writeBuffer(b, 0, new Uint32Array(1))); },
    // the places for the looks of one moment, and the mark that says they are there
    places: () => detail.map((b) => [b, one, 4]), mark(m) { detail.forEach((b) => device.queue.writeBuffer(b, 0, new Uint32Array([m + 1]))); } }; return E;
}
