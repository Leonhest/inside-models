// SigLIP 2: one half looks at the photo, the other reads words.
import { $, button, press, stop, nav, card } from './stage.js?v=15';
import { wake } from './rest.js?v=1';
import { createNetwork } from './network.js?v=14';
import { createText } from './gemma.js?v=1';
import { createNets } from './nets.js?v=2';
import { createPhoto, belongs, flat, clamp, SHOW, HINT } from './photo.js?v=2';
import { createTabs, keys } from './tabs.js?v=5';
nav(); const device = await card((a) => { if (!a.features.has('shader-f16')) stop('This graphics card cannot run the model here.'); return { requiredFeatures: ['shader-f16'] }; }), format = navigator.gpu.getPreferredCanvasFormat();
let nets, text, plain, shelf, vec; try { const got = [0, 0], show = (i) => (v) => { got[i] = v; $('#bar').style.setProperty('--p', `${(got[0] + got[1]) / 2 * 100}%`); }, file = (f, as) => fetch('assets/sig/' + f).then((r) => { if (!r.ok) throw new Error(f); return r[as](); });
  nets = [await createNetwork(device, format, show(0), 'eyes', 'assets/sig/'), await createNetwork(device, format, show(1), 'words', 'assets/sig/words/')]; text = await createText(); plain = new Float32Array(await file('plain.bin', 'arrayBuffer')); shelf = await file('shelf.json', 'json'); vec = nets[0].E.floats(await file('shelf_siglip.bin', 'arrayBuffer')); } catch (e) { console.error(e); stop('The model could not be loaded.'); }
const [eyes, wordy] = nets, W = 768, dot = (a, b, i = 0, j = 0) => { let q = 0; for (let k = 0; k < W; k++) q += a[i + k] * b[j + k]; return q; };

let P, face = null, stamp = 0, rgba = null; const eye = flat(224, { willReadFrequently: true }), page = flat(SHOW), pct = (v) => (v < .01 ? 'under 1 %' : `${Math.round(v * 100)} %`);
const paint = () => { if (P?.source) P.paint(); const t = wordy.hover || wordy.pin ? wordy.probe : null; [...$('#tokens').children].forEach((e, i) => { e.style.background = t ? `rgba(255,170,60,${(clamp(t[i]) * .75).toFixed(2)})` : ''; e.classList.toggle('now', wordy.patch === i); }); };
const say = () => { $('#hint').textContent = N.hint() ?? P.hint() ?? (P.patch >= 0 ? 'Bright: what SigLIP 2 thinks belongs with this patch. Gold: the neurons it fires. Blue: where it looks.' : found && typed ? (found.top > .045 ? `SigLIP 2 finds “${typed}” here.${found.whole >= .01 ? ` As a caption for the whole photo it fits ${pct(found.whole)}.` : ''}` : `SigLIP 2 does not see “${typed}” clearly in this photo.`) : HINT); };
const N = createNets(device, format, nets, { info: [['Eyes', 'look at the photo'], ['Words', 'read what you type']], words: [wordy], mid: [9, 8, 10.5], far: [0, 25, 32], paint, say: () => P && say(), onPatch: (i) => P.point(i), onKeep: () => P.keep(P.patch), parts: ['where each of a block’s 12 heads looks', '3 072 per block, brighter when they fire more than usual'] }), { s } = N;
P = createPhoto({ say, onSource(k) { tries(k); tabs.moved(); }, onPatch(i) { eyes.patch = i; eyes.peek = i >= 0 && i !== P.kept; eyes.send(); }, veil: () => N.veil(P.patch, face?.like(P.patch)) ?? (P.patch < 0 && !eyes.hover && !eyes.pin ? found?.map : null),
  onShoot() { eye.drawImage(P.big.canvas, 0, 0, 224, 224); rgba = eye.getImageData(0, 0, 224, 224).data; stamp++; if (!P.live) face = found = null; } });

// ------------------------------------------------------------ words
const TRY = { moon: ['a visor', 'the american flag', 'a boot', 'gloves', 'a shadow', 'a dog'], spacewalk: ['an astronaut', 'a helmet', 'clouds', 'the ocean', 'black sky', 'a dog'], earth: ['africa', 'antarctica', 'clouds', 'the ocean', 'black sky', 'a dog'], groceries: ['chocolate', 'a hand', 'milk', 'a conveyor belt', 'text', 'a dog'], camera: ['a face', 'a hand', 'hair', 'a wall', 'a window'] };
let typed = '', word = '', rows = null, found = null, wordStamp = 0, timer = 0, meaning = null;
async function ask(w, here = true) { w = w.trim(); if (here) word = w; typed = w; const n = ++wordStamp; found = null; meaning = null; tries(P.source); if (!w) { $('#tokens').replaceChildren(); paint(); say(); return; } const a = text.ids(`this is a photo of ${w}.`), r = await text.rows(a, wordy.E.floats); if (n !== wordStamp) return; rows = r; wordy.patch = -1; wordy.send(); $('#tokens').replaceChildren(...a.slice(0, a.indexOf(1) + 1).map((id, i) => { const e = document.createElement('span'); e.textContent = text.name(id); e.onclick = () => { wordy.patch = wordy.patch === i ? -1 : i; wordy.send(); paint(); say(); wake(); }; return e; }));
  page.fillStyle = '#0c0d10'; page.fillRect(0, 0, SHOW, SHOW); page.fillStyle = '#f2f1ec'; page.textAlign = 'center'; page.textBaseline = 'middle'; a.forEach((id, i) => { const t = text.name(id); if (!t) return; page.font = `${Math.min(52, 190 / Math.max(3, t.length))}px sans-serif`; page.fillText(t, i % 8 * 128 + 64, (i / 8 | 0) * 128 + 64); }); ready = n; wake(); } let ready = 0;
$('#question').oninput = (e) => { clearTimeout(timer); timer = setTimeout(() => ask(e.target.value).catch(console.error), 280); }; $('#ask').onsubmit = (e) => { e.preventDefault(); clearTimeout(timer); ask($('#question').value); };
const tries = (k) => { $('#try').replaceChildren(); for (const w of TRY[k] ?? []) press(button(w, $('#try'), () => { $('#question').value = w; ask(w); }), w === word); };
// how much better a patch fits this word than it fits plain words such as "an object" or "a wall"
function find() { found = null; if (meaning && face && typed) { const map = new Float32Array(196), v = face.sum.where.map((q, j) => dot(q, meaning) - face.base[j]), top = Math.max(...v); v.forEach((x, j) => { map[j] = clamp((x / Math.max(top, .06) - .3) / .5); }); found = { map, top, whole: 1 / (1 + Math.exp(-(dot(face.sum.pool, meaning) * shelf.scale + shelf.bias))) }; } paint(); say(); }
async function read() { const key = wordStamp, m = await wordy.E.meaning(); if (key !== wordStamp) return; meaning = m; if (tabs.view === 'shelf') tabs.fits(Float32Array.from({ length: 64 }, (_, i) => dot(vec, m, i * W)), typed); find(); }
async function looked() { const key = stamp, a = eyes.E.floats(await eyes.E.read(eyes.E.fin)), f = { like: belongs(a, W) }; f.sum = await eyes.E.sum(); f.base = f.sum.where.map((q) => { let b = 0; for (let r = 0; r < plain.length; r += W) b += dot(q, plain, 0, r); return b * W / plain.length; }); if (key !== stamp && !P.live) return; face = f; find(); }

const tabs = createTabs(s, device, format, { name: 'SigLIP 2', dir: (k) => `group/siglip/${k}`, shelf: () => 'siglip', photo: () => P.source, pick: (k) => P.use(k), words: { ask: (w) => ask(w, false).catch(console.error), back: () => { $('#question').value = word; ask(word); }, tries: ['chocolate', 'milk', 'cheese', 'something cold', 'something for laundry', 'yellow packaging'] },
  about: { network: 'SigLIP 2 learned from pictures with words. One half looks at the photo, the other reads what you type, so you can ask it to find something. It runs live on your GPU.', groups: 'Each dot is one patch of the photo. Patches SigLIP 2’s eyes see as alike sit together and share a colour.', shelf: '64 products, placed by what SigLIP 2 finds alike. It was not trained on them.' } });
keys(tabs, s, { arrow: N.arrow, escape() { N.picked() ? N.pin(null) : P.kept >= 0 ? P.drop() : N.escape(); } });

document.body.classList.remove('loading'); const first = tabs.first.photo ?? 'moon'; await P.use(first); $('#question').value = TRY[first][0]; await ask(TRY[first][0]); tabs.to(tabs.first.view); let working = true;
s.run((dt, pass, m, proj, enc) => { if (P.live) P.shoot(); const put = (c, tex) => device.queue.copyExternalImageToTexture({ source: c }, { texture: tex }, [SHOW, SHOW]);
  working = N.step(dt, enc, (n) => (n === wordy ? ready && { key: ready, done: read, feed(E, tex) { put(page.canvas, tex); E.words(rows); } } : rgba && { key: P.live ? 'live' : stamp, live: P.live, done: looked, feed(E, tex) { put(P.big.canvas, tex); E.input(rgba); } }));
  const p = pass(); if (tabs.view === 'network') N.draw(p, m, proj, dt); p.end(); }, () => working || P.live);
