// The saved run of Qwen: its answer to one question about each ready photo, and what was inside it. See js/saved.js, made by tools/saved_make.html?page=sees
import { dated } from './dated.js?v=1';
import { EYE, TEXT, SEE, NEURONS } from './vlm.js?v=13';
import { EYEN, WORDY } from './sees.js?v=22';
import { take, early, pour, halves } from './saved.js?v=17';
export const HEADS = 6 * 8 * SEE, SHEETS = TEXT * 16, LOOKED = 12 * EYE * 784, PIECE = EYE * EYEN + TEXT * NEURONS + 6 * SEE + HEADS + LOOKED;      // bytes per patch in _patches.bin
const DIR = 'assets/vlm/saved/', url = (name, k) => `${DIR}${name}_${k}.bin`;
export function savedQwen(device) {
  const open = async (name, k, n) => { const b = new Uint8Array(n); await pour(device, await take(url(name, k)), [[b]]); return b; };
  return { early: (name, seen) => { early(url(name, 'eyes')).catch(() => {}); return early(url(name, 'run'), seen); },
    // one photo: { fire, looks, see, said: [{ piece, top, lean, u, raw, heads, sheets }], calls, heat, about }
    async load(name) { const meta = await fetch(dated(`${DIR}${name}.json`)).then((r) => { if (!r.ok) throw new Error(name); return r.json(); }), one = WORDY + HEADS + SHEETS * 4, first = EYE * EYEN, c = EYE * 784 * 16, s = SEE * 1024 * 2, [b, e] = await Promise.all([open(name, 'run', first + c + s + meta.said.length * one), open(name, 'eyes', EYE * 12 * 788)]), top = new Float32Array(e.buffer, EYE * 12 * 784), all_ = Float32Array.from(e.subarray(0, EYE * 12 * 784), (v, i) => v / 255 * top[i / 784 | 0]); let patches = null, neurons = null;
      const said = meta.said.map((w, k) => { const at = first + c + s + k * one, u = b.slice(at, at + WORDY); return { ...w, u, raw: u.subarray(0, TEXT * NEURONS), heads: b.slice(at + WORDY, at + WORDY + HEADS), sheets: new Float32Array(b.slice(at + WORDY + HEADS, at + one).buffer) }; });
      return { said, calls: meta.calls, heat: meta.heat, fire: b.subarray(0, first), looks: all_, see: halves(b.buffer, first + c, SEE * 1024),
        ahead() { patches ??= open(name, 'patches', SEE * (PIECE + 12 * EYE * 4)); neurons ??= open(name, 'neurons', (EYE * EYEN * 784 + TEXT * NEURONS * SEE) / 2); patches.catch(() => { patches = null; }); neurons.catch(() => { neurons = null; }); },
        // what the page asks the model when you point at a patch or a neuron
        async about(q) { this.ahead(); if (q.t === 'neuron') { const n = q.eye ? 784 : SEE, at = (q.eye ? (q.l * EYEN + q.i) * 784 : EYE * EYEN * 784 + (q.l * NEURONS + q.i) * SEE) / 2, d = (await neurons).subarray(at, at + n / 2); return { map: Float32Array.from({ length: n }, (_, i) => ((d[i >> 1] >> (i % 2 * 4)) & 15) / 15) }; }
          const all = await patches; let at = q.p * PIECE; const next = (n) => all.subarray(at, at += n), fire8 = next(EYE * EYEN), u = new Uint8Array(WORDY); u.set(next(TEXT * NEURONS)); const seen = next(6 * SEE), heads = next(HEADS), l = next(LOOKED), most = new Float32Array(all.buffer, SEE * PIECE + q.p * 12 * EYE * 4, 12 * EYE), looks = Float32Array.from(l, (v, i) => v / 63 * most[i / 784 | 0]);
          let o = TEXT * NEURONS; for (let k = 0; k < TEXT; k++) if (k % 4 === 3) { u.set(seen.subarray((k >> 2) * SEE, (k >> 2) * SEE + SEE), o); o += SEE; } else o += 4096; return { fire8, looks, word: { u, heads } }; } }; } };
}
