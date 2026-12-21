// Turning parts off, and how the rest responds. The model really runs without them; the untouched model runs on the same photo to compare with.
import { $ } from './stage.js?v=30';
import { section } from './switch.js?v=15';
import { wake } from './rest.js?v=1';
// nets: those whose engine can do this. N: { list, only, panel, paint, say, name, marks }
export function createCuts(all, N) {
  const nets = all.filter((n) => n.E.cut), solo = all.length === 1; if (!nets.length) return null;
  const LAST = Math.max(...nets.map((n) => n.blocks)), resp = document.createElement('div'); resp.id = 'resp'; resp.className = 'net'; resp.hidden = true;
  resp.innerHTML = '<svg role="img" preserveAspectRatio="none"></svg><p><b></b><span><i></i>more active <i class="less"></i>less active</span></p>'; $('#only').before(resp); const svg = resp.querySelector('svg'), note = resp.querySelector('b'), key = resp.querySelector('span');
  // which neurons go first when a share of them is off: a fixed shuffle, so the same share is always the same neurons
  const order = (seed, m) => { let q = seed * 7919 + 17; const next = () => ((q = (Math.imul(q, 1664525) + 1013904223) >>> 0) / 2 ** 32), a = Uint16Array.from({ length: m }, (_, i) => i); for (let i = m - 1; i; i--) { const j = (next() * (i + 1)) | 0; [a[i], a[j]] = [a[j], a[i]]; } const r = new Uint16Array(m); a.forEach((v, i) => { r[v] = i; }); return r; };
  for (const n of nets) n.off = Array.from({ length: n.blocks }, (_, l) => ({ attn: false, mlp: false, heads: new Set(), cells: new Set(), share: 0, rank: null, l }));
  const some = (o) => o.attn || o.mlp || o.heads.size > 0 || o.cells.size > 0 || o.share > 0, any = () => nets.some((n) => n.off.some(some)), set = (o, d) => (d.mode === 1 ? o.cells : o.heads), layer = (n, d) => !!n.off?.[d.l][d.mode === 1 ? 'mlp' : 'attn'];
  const random = (n, d) => { const o = n.off?.[d.l]; return !!o && d.mode === 1 && o.share > 0 && o.rank[d.at] < o.share * n.cells; };
  // "attention in block 3, some neurons in blocks 5–7"
  const text = () => { const of = {}; for (const n of nets) n.off.forEach((o) => { if (!some(o)) return; const k = o.attn && o.mlp ? 'all' : [o.attn ? 'attention' : o.heads.size ? 'some heads' : '', o.mlp ? 'neurons' : o.cells.size || o.share ? 'some neurons' : ''].filter(Boolean).join(' and '); (of[k] ??= []).push(o.l + 1); }); const runs = (a) => { const r = []; for (const x of a) r.at(-1)?.[1] === x - 1 ? r.at(-1)[1] = x : r.push([x, x]); return `block${a.length > 1 ? 's' : ''} ${r.map(([x, y]) => (x === y ? x : `${x}–${y}`)).join(', ')}`; }; return Object.entries(of).map(([k, a]) => (k === 'all' ? runs(a) : `${k} in ${runs(a)}`)).join('; '); };
  const C = { any, layer, random, list: text, async ready() { while (busy || waiting.size) await new Promise((ok) => setTimeout(ok, 20)); }, gone: (n, d) => layer(n, d) || random(n, d) || !!n.off && set(n.off[d.l], d).has(d.at) };
  // changes reach the engine one after another; while one is on its way, only the newest state of a block matters
  const waiting = new Map(); let busy = false, failed = false;
  async function flush() { if (busy) return; busy = true; try { while (waiting.size) { const [k, [n, l]] = waiting.entries().next().value; waiting.delete(k); const o = n.off[l], cells = new Set(o.cells), rank = o.rank, first = o.share * n.cells, off = some(o) ? { attn: o.attn, mlp: o.mlp, heads: new Set(o.heads), cells: (i) => cells.has(i) || (first > 0 && rank[i] < first) } : null; await n.E.cut(l, off); n.mark(l, off); n.cutNo++; wake(); } } catch (e) { console.error(e); failed = true; } busy = false; show(); }
  const send = (n, l) => { waiting.set(`${nets.indexOf(n)} ${l}`, [n, l]); flush(); };
  const changed = () => { for (const n of nets) n.compare = any(); show(); N.panel(); N.paint(); N.say(); wake(); };
  C.dot = (n, d) => { const q = set(n.off[d.l], d); q.has(d.at) ? q.delete(d.at) : q.add(d.at); send(n, d.l); changed(); };
  // for the blocks that are shown, or all of them
  const shown = () => nets.filter((n) => N.list().includes(n)).flatMap((n) => n.off.filter((o) => !N.only().size || N.only().has(o.l)).map((o) => [n, o]));
  const part = (name, keys) => { const off = () => { const q = shown(); return q.length > 0 && q.every(([, o]) => keys.every((k) => o[k])); }; return [name, off, () => { const v = !off(); for (const [n, o] of shown()) { for (const k of keys) o[k] = v; send(n, o.l); } changed(); }]; };
  const sec = section([part('Attention', ['attn']), part('Neurons', ['mlp']), part('Whole block', ['attn', 'mlp'])], { shown: N.only, any, reset() { for (const n of nets) n.off.forEach((o) => { if (!some(o)) return; o.attn = o.mlp = false; o.share = 0; o.heads.clear(); o.cells.clear(); send(n, o.l); }); changed(); } });
  const share = document.createElement('label'); share.innerHTML = 'Random neurons <input type="range" min="0" max="100" value="0"><i>0 %</i>'; sec.back.before(share); const slide = share.querySelector('input');
  slide.oninput = () => { const v = slide.value / 100; for (const [n, o] of shown()) { if (v) o.rank ??= order(o.l + 1, n.cells); o.share = v; send(n, o.l); } changed(); };

  // how alike the patches are to the untouched model after each block: 1 is no difference
  C.read = async (n) => { if (!n.off) return; if (!any() || !n.based) { n.drift = null; show(); return; } const no = n.cutNo, d = await n.E.drift(), { T, PRE } = n.E.K; if (no !== n.cutNo) return; n.drift = Array.from({ length: n.blocks }, (_, l) => { let q = 0; for (let t = PRE; t < T; t++) q += d[l * T + t]; return q / (T - PRE); }); const far = Float32Array.from(d.subarray((n.blocks - 1) * T + PRE, n.blocks * T), (v) => 1 - v), hi = Math.max(.02, ...far), lo = Math.min(...far); n.moved = far.map((v) => Math.max(0, v - lo * .7) / (hi - lo * .7)); show(); N.paint(); N.say(); };
  C.veil = () => (solo && any() && nets[0].drift ? nets[0].moved : null); C.text = () => (C.veil() ? 'Bright: the patches that changed most.' : null);
  const near = (v) => (v > .99 && v < .9995 ? v.toFixed(3) : v.toFixed(2)); let at = -1, now = null;
  function show() {
    sec.show(); const v = Math.round(Math.min(1, ...shown().map(([, o]) => o.share)) * 100); if (+slide.value !== v) slide.value = v; share.querySelector('i').textContent = `${v} %`; N.marks((k) => nets.some((n) => k < n.blocks && some(n.off[k])));
    resp.hidden = !any(); now = nets.find((n) => N.list().includes(n) && n.off.some(some) && n.drift); const ns = 'http://www.w3.org/2000/svg'; svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${LAST * 10} 40`);
    if (now) now.drift.forEach((d, k) => { const h = Math.max(0, d) * 40; for (const [y, t, c] of [[0, 40, 'full'], [40 - h, h, some(now.off[k]) ? 'cut' : 'left']]) { const r = document.createElementNS(ns, 'rect'); for (const [a, b] of Object.entries({ x: k * 10 + 1, y, width: 8, height: t, class: c })) r.setAttribute(a, b); r.onpointerenter = () => { at = k; words(); }; r.onpointerleave = () => { at = -1; words(); }; svg.append(r); } });
    svg.style.display = now ? '' : 'none'; key.hidden = !now; words();
  }
  function words() { const text = failed ? 'That did not work. Reload the page.' : !now ? '' : `${at >= 0 ? `After block ${at + 1}` : solo ? 'Output' : `${N.name(now)}, output`}: ${near(now.drift[at < 0 ? now.blocks - 1 : at])} similar to normal`; if (note.textContent !== text) note.textContent = text; svg.setAttribute('aria-label', now ? `Similar to normal after each block: ${now.drift.map((d) => d.toFixed(2)).join(', ')}` : ''); }
  C.show = show; return C;
}
