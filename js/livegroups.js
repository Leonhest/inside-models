// Grouping worked out here and now: any photo, with the model as it is, also with parts of it switched off. 64 x 64 patches instead of the 128 x 128 of the ready ones.
import { createBigRun, SIDE, NEAR } from './bigrun.js?v=6';
import { flat } from './photo.js?v=18';
// key(): [which model it is, what is off or '' for nothing]. ready(): resolves when the engine has caught up with that
// a dot is linked to its closest 10: a quarter of the 40 in the ready groupings, as there are a quarter of the dots
const LINKS = 10;
// how large an arrangement was before it was made to fit: UMAP leaves a dot about .3 from its fifth neighbour. Started smaller, the groups swell into each other; larger, they shrink to clumps
const sizeOf = (p, n) => { const all = Array.from({ length: n }, (_, i) => i).filter((i) => p[i * 3] || p[i * 3 + 1] || p[i * 3 + 2]), some = all.filter((_, k) => k % 16 === 0), five = some.map((i) => { const near = [9, 9, 9, 9, 9]; for (const j of all) { if (j === i) continue; const d = Math.hypot(p[i * 3] - p[j * 3], p[i * 3 + 1] - p[j * 3 + 1], p[i * 3 + 2] - p[j * 3 + 2]); if (d < near[4]) { near[4] = d; near.sort((a, b) => a - b); } } return near[4]; }).sort((a, b) => a - b); return Math.min(20, Math.max(3.5, .3 / five[five.length >> 1])); };
export function createLiveGroups(E, { key, ready }) {
  const N = SIDE * SIDE, runs = {}; let worker = null, job = 0, kept = [];
  const stop = () => { job++; worker?.terminate(); worker = null; };
  // ready: gives a ready grouping of the same photo, and whether it is from the same model. Resolves to null when stopped
  async function make(name, picture, ready_, tell) {
    stop(); const id = job, on = () => id === job; await ready(); if (!on()) return null; const [model, off] = key(); kept = kept.filter((r) => r.name === name && r.picture === picture); const had = kept.find((r) => r.model === model && r.off === off); if (had) return had.raw;
    // what to lie close to: the same model with nothing off, first of all
    const whole = kept.find((r) => r.model === model && !r.off), other = whole ? null : await ready_?.(), guide = whole ? guideOf(whole.raw) : other && (other.same || !kept.length) ? guideOf(other.raw) : kept.length ? guideOf(kept.at(-1).raw) : null; if (!on()) return null;
    const tiles = name === 'groceries'; tell('Reading the photo.'); const run = runs[tiles] ??= await createBigRun(E, tiles), S = run.size; if (!on()) return null; const g = flat(S, { willReadFrequently: true }); g.drawImage(picture, 0, 0, S, S); const px = g.getImageData(0, 0, S, S).data;
    const w = worker = new Worker(new URL('./groupwork.js?v=8', import.meta.url), { type: 'module' }), done = new Promise((ok, no) => { w.onerror = (e) => no(new Error(e.message)); w.onmessage = ({ data: m }) => { if (m.done) ok(m.done); else if (on()) tell(`Arranging the patches, ${Math.round((13 - m.left) / 13 * 100)} %.`); }; }); done.catch(() => {});
    const there = await run(px, (l, r) => { if (!l) w.postMessage({ start: { there: r.there, near: LINKS, sent: NEAR } }); w.postMessage({ level: l, unit: r.unit, near: r.near }, [r.unit, r.near.buffer]); if (l) tell(`Reading the photo, block ${l} of 12.`); }, on); if (!there) return null; w.postMessage({ end: { guide } }); const d = await done; if (!on()) return null; w.terminate(); worker = null;
    const small = flat(SIDE); small.drawImage(picture, 0, 0, SIDE, SIDE); const p = small.getImageData(0, 0, SIDE, SIDE).data, L = d.feats.length, col = new Uint8Array((L + 1) * N * 3); for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) col[i * 3 + c] = there[i] ? Math.max(1, p[i * 4 + c]) : 0; for (let i = 0; i < d.col.length; i++) col[N * 3 + i] = Math.min(1, Math.max(.06, .5 + d.col[i] * .27)) * 255;
    const raw = { size: d.size, G: SIDE, pos: d.pos, unit: 1, col, feats: d.feats, meta: { blocks: L - 1, scale2: d.scale2, empty: there.includes(0) } }; kept = [...kept.filter((r) => !r.off), { name, picture, model, off, raw }]; return raw;
  }
  // the places and colours after every block of another grouping. Of a ready one, one dot of every 2 x 2 patches
  function guideOf({ G, pos, unit, col, meta, size }) { const q = G / SIDE, L = (meta.blocks ?? 12) + 1, n = G * G, a = new Float32Array(L * N * 3), b = new Float32Array(L * N * 3); for (let l = 0; l < L; l++) for (let i = 0; i < N; i++) { const f = ((i / SIDE) | 0) * q * G + i % SIDE * q; let t = f; if (q > 1) { const four = [f, f + 1, f + G, f + G + 1].filter((v) => col[v * 3] + col[v * 3 + 1] + col[v * 3 + 2]), far = (v) => four.reduce((s, w) => s + Math.hypot(pos[(l * n + v) * 3] - pos[(l * n + w) * 3], pos[(l * n + v) * 3 + 1] - pos[(l * n + w) * 3 + 1], pos[(l * n + v) * 3 + 2] - pos[(l * n + w) * 3 + 2]), 0); let best = Infinity; for (const v of four) { const d = far(v); if (d < best) { best = d; t = v; } } } for (let c = 0; c < 3; c++) { a[(l * N + i) * 3 + c] = pos[(l * n + t) * 3 + c] * unit; b[(l * N + i) * 3 + c] = (col[((l + 1) * n + t) * 3 + c] / 255 - .5) / .27; } } return { pos: a, col: b, size: size ?? Array.from({ length: L }, (_, l) => sizeOf(a.subarray(l * N * 3, (l + 1) * N * 3), N)) }; }
  return { make, stop };
}
