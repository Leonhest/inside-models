// Switching parts off, and how the rest responds. The model really runs without them; the untouched model runs on the same photo to compare with.
import { $, button, press, count } from './stage.js?v=17';
import { wake } from './rest.js?v=1';
// nets: those whose engine can do this. N: { list, single, title, panel, paint, say }
export function createCuts(all, N, s) {
  const nets = all.filter((n) => n.E.cut), solo = all.length === 1, LAST = Math.max(...nets.map((n) => n.blocks)); if (!nets.length) return null;
  const box = document.createElement('div'); box.className = 'net'; box.id = 'cuts'; box.innerHTML = '<span class="lab">Switch off <small>and see how the rest responds</small></span><div class="chips"></div><div id="resp" hidden><svg role="img" preserveAspectRatio="none"></svg><p></p></div>'; $('#only').before(box);
  const row = box.querySelector('.chips'), resp = box.querySelector('#resp'), svg = resp.querySelector('svg'), note = resp.querySelector('p');
  // which neurons go first when a share of them is switched off: a fixed shuffle, so the same share is always the same neurons
  const order = (seed, m) => { let q = seed * 7919 + 17; const next = () => ((q = (Math.imul(q, 1664525) + 1013904223) >>> 0) / 2 ** 32), a = Uint16Array.from({ length: m }, (_, i) => i); for (let i = m - 1; i; i--) { const j = (next() * (i + 1)) | 0; [a[i], a[j]] = [a[j], a[i]]; } const r = new Uint16Array(m); a.forEach((v, i) => { r[v] = i; }); return r; };
  for (const n of nets) n.off = Array.from({ length: n.blocks }, (_, l) => ({ all: false, heads: new Set(), cells: new Set(), share: 0, rank: null, l }));
  const some = (o) => o.all || o.heads.size || o.cells.size || o.share > 0, any = () => nets.some((n) => n.off.some(some)), gone = (n, d) => { const o = n.off?.[d.l]; return !!o && (o.all || (d.mode === 1 ? o.cells.has(d.at) || (o.share > 0 && o.rank[d.at] < o.share * n.cells) : o.heads.has(d.at))); };
  const C = { on: false, gone, any };
  // changes reach the engine one after another; while one is on its way, only the newest state of a block matters
  const waiting = new Map(); let busy = false, failed = false;
  async function flush() { if (busy) return; busy = true; try { while (waiting.size) { const [k, [n, l]] = waiting.entries().next().value; waiting.delete(k); const o = n.off[l], cut = o.share * n.cells; if (o.share > 0) o.rank ??= order(l + 1, n.cells); const rank = o.rank, picked = new Set(o.cells); const off = some(o) ? { all: o.all, heads: new Set(o.heads), cells: (i) => picked.has(i) || (cut > 0 && rank[i] < cut) } : null; await n.E.cut(l, off); n.mark(l, off); n.cutNo++; wake(); } } catch (e) { console.error(e); failed = true; } busy = false; show(); }
  const send = (n, l) => { waiting.set(`${nets.indexOf(n)} ${l}`, [n, l]); flush(); };
  let first = true; const changed = () => { if (first && any()) { first = false; compare(true); } show(); N.panel(); N.say(); wake(); };
  C.dot = (n, d) => { if (!n.off) return; const o = n.off[d.l], q = d.mode === 1 ? o.cells : o.heads; if (o.all) { o.all = false; } else if (d.mode === 1 && o.share > 0 && gone(n, d) && !q.has(d.at)) return; else q.has(d.at) ? q.delete(d.at) : q.add(d.at); send(n, d.l); changed(); };
  C.block = (l) => { const q = nets.filter((n) => l < n.blocks && N.list().includes(n)), v = !q.every((n) => n.off[l].all); for (const n of q) { n.off[l].all = v; send(n, l); } changed(); };
  const blockOff = (l) => { const q = nets.filter((n) => l < n.blocks && N.list().includes(n)); return q.length > 0 && q.every((n) => n.off[l].all); };
  const mode = button('Click to switch off', row, () => { C.on = !C.on; press(mode, C.on); N.say(); wake(); }), one = button('', row, () => C.block(N.single()));
  const share = document.createElement('label'); share.innerHTML = 'Random neurons <input type="range" min="0" max="100" step="1" value="0"><i>0 %</i>'; row.append(share); const slide = share.querySelector('input');
  slide.oninput = () => { const v = slide.value / 100, l = N.single(); for (const n of nets) if (N.list().includes(n)) n.off.forEach((o) => { if (l >= 0 && o.l !== l) return; o.share = v; send(n, o.l); }); changed(); };
  const diff = button('Show what changed', row, () => compare(!C.compare)), back = button('Put it all back', row, () => { for (const n of nets) n.off.forEach((o) => { if (!some(o)) return; o.all = false; o.share = 0; o.heads.clear(); o.cells.clear(); send(n, o.l); }); changed(); });
  function compare(v) { C.compare = v; for (const n of nets) n.compare = v; N.paint(); N.say(); show(); wake(); }
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && C.on) mode.click(); });

  // how alike the patches are to the untouched model after each block: 1 is no difference
  C.read = async (n) => { if (!n.off) return; if (!any() || !n.based) { n.drift = null; show(); return; } const no = n.cutNo, d = await n.E.drift(), { T, PRE } = n.E.K; if (no !== n.cutNo) return; n.drift = Array.from({ length: n.blocks }, (_, l) => { let q = 0; for (let t = PRE; t < T; t++) q += d[l * T + t]; return q / (T - PRE); }); const far = Float32Array.from(d.subarray((n.blocks - 1) * T + PRE, n.blocks * T), (v) => 1 - v), hi = Math.max(.02, ...far), lo = Math.min(...far); n.moved = far.map((v) => Math.max(0, v - lo * .7) / (hi - lo * .7)); show(); N.paint(); N.say(); };
  C.veil = () => (solo && C.compare && any() && nets[0].drift ? nets[0].moved : null);
  C.hint = (n, d) => (!C.on || !n.off ? null : gone(n, d) ? 'Switched off. Click to put it back.' : 'Click to switch it off.');
  C.text = () => (C.on ? 'Click a neuron, a head or a block number to switch it off.' : C.veil() ? 'Bright: the patches whose final answer changed most.' : null);
  const near = (v) => (v > .99 && v < .9995 ? v.toFixed(3) : v.toFixed(2)); let tall = null, at = -1, shown = null;
  function show() {
    const on = any(), l = N.single(); back.hidden = diff.hidden = !on; press(diff, !!C.compare); one.hidden = l < 0; if (l >= 0) { const v = blockOff(l); one.textContent = v ? `Put block ${l + 1} back` : `Switch off block ${l + 1}`; press(one, v); }
    const q = nets.filter((n) => N.list().includes(n)), of = q.flatMap((n) => n.off.filter((o) => l < 0 || o.l === l)), v = of.length && of.every((o) => o.share === of[0].share) ? of[0].share : Math.max(0, ...of.map((o) => o.share)); if (document.activeElement !== slide || !v) slide.value = Math.round(v * 100); share.querySelector('i').textContent = `${Math.round(v * 100)} %`; share.firstChild.textContent = l < 0 ? 'Random neurons ' : `Random neurons in block ${l + 1} `;
    N.marks((k) => nets.some((n) => k < n.blocks && some(n.off[k])));
    shown = q.filter((n) => n.off.some(some)); resp.hidden = !on; const ns = 'http://www.w3.org/2000/svg'; svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${LAST * 10} 40`);
    const n = shown.find((n) => n.drift); if (n) n.drift.forEach((d, k) => { const h = Math.max(0, d) * 40; for (const [y, t, c] of [[0, 40, 'full'], [40 - h, h, some(n.off[k]) ? 'cut' : 'left']]) { const r = document.createElementNS(ns, 'rect'); for (const [a, b] of Object.entries({ x: k * 10 + 1, y, width: 8, height: t, class: c })) r.setAttribute(a, b); r.onpointerenter = () => { at = k; words(); }; r.onpointerleave = () => { at = -1; words(); }; svg.append(r); } });
    svg.style.display = n ? '' : 'none'; words(); if (tall !== box.offsetHeight) { tall = box.offsetHeight; s.fit(); wake(); }
  }
  function words() { const n = shown?.find((n) => n.drift), name = (n) => (solo ? '' : `${N.name(n)}: `), text = failed ? 'That did not work. Reload the page.' : !any() ? '' : !n ? 'Nothing to compare with while the camera runs.' : at >= 0 ? `${name(n)}After block ${at + 1}: ${near(n.drift[at])} alike.` : `${name(n)}The final answer is ${near(n.drift.at(-1))} alike to the untouched model’s, where 1 is the same.${C.compare ? ' White dots fire more than before, bright red ones less.' : ''}`; if (note.textContent !== text) note.textContent = text; svg.setAttribute('aria-label', n ? `Alike after each block: ${n.drift.map((d) => d.toFixed(2)).join(', ')}` : ''); }
  C.show = show; show(); return C;
}
