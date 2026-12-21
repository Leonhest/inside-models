// DINOv3, running live. The original from Meta, or on your own computer one trained further from it (js/own.js).
import { $, button, press, choice, stop, nav, card } from './stage.js?v=30';
import { own as mine } from './own.js';
import { wake } from './rest.js?v=1';
import { createNetwork } from './network.js?v=30';
import { createNets } from './nets.js?v=39';
import { createPhoto, belongs, flat, SHOW, HINT } from './photo.js?v=18';
import { createLiveGroups } from './livegroups.js?v=21';
import { createTabs, keys } from './tabs.js?v=26';
import { expose } from './saved.js?v=14';
import { savedDino } from './savedmodels.js?v=17';
// a graphics card without 16-bit numbers cannot run it: then the page shows a saved run. ?saved shows it anywhere
let saved = new URLSearchParams(location.search).has('saved'); nav(); const device = await card((a) => { saved ||= !a.features.has('shader-f16'); if (saved) $('#msg').textContent = 'Loading'; return saved ? {} : { requiredFeatures: ['shader-f16'] }; }), own = saved ? null : mine, format = navigator.gpu.getPreferredCanvasFormat();
const bar = (v) => $('#bar').style.setProperty('--p', `${v * 100}%`); let net; try { net = await createNetwork(device, format, bar, 'dino', 'assets/live/', saved ? savedDino(device) : null); } catch (e) { console.error(e); stop('The model could not be loaded.'); }

let P, like = null, stamp = 0, rgba = null; const eye = flat(224, { willReadFrequently: true });
const paint = () => P?.source && P.paint(), say = () => { $('#hint').textContent = N.hint() ?? P.hint() ?? (P.source === 'draw' ? 'Draw on the square and watch the network react.' : P.patch >= 0 ? 'Bright: what DINOv3 thinks belongs with this patch.' : N.cutText() ?? HINT); };
const N = createNets(device, format, [net], { info: [['DINOv3', '']], mid: [8.4, 8, 10.2], far: [0, 23], paint, say: () => P && say(), onPatch: (i) => P.point(i), onKeep: () => P.keep(P.patch), parts: ['where each of a block’s 12 heads looks', '3 072 per block, brighter when they fire more than usual'] }), { s } = N;

// ------------------------------------------------------------ drawing
const pad = flat(SHOW), PAPER = '#e9e7e0', INKS = { Black: '#14130f', White: '#ffffff', Red: '#d3271f', Orange: '#ee7d1b', Yellow: '#f6cf2b', Green: '#2f9440', Blue: '#2460cf', Purple: '#7b3fa8', Brown: '#7a4a26' }; let ink = 'Black', erasing = false;
const blank = () => { pad.fillStyle = PAPER; pad.fillRect(0, 0, SHOW, SHOW); }; blank(); const stroke = (a, b) => { pad.strokeStyle = erasing ? PAPER : INKS[ink]; pad.lineWidth = SHOW * (erasing ? .1 : .04); pad.lineCap = 'round'; pad.beginPath(); pad.moveTo(a[0] * SHOW, a[1] * SHOW); pad.lineTo(b[0] * SHOW + .01, b[1] * SHOW); pad.stroke(); };
const inkEls = Object.entries(INKS).map(([n, c]) => { const b = button('', $('#draw'), () => { ink = n; erasing = false; pens(); }); b.className = 'ink'; b.style.setProperty('--ink', c); b.title = n; b.setAttribute('aria-label', n); return [b, n]; }), eraseB = button('Erase', $('#draw'), () => { erasing = !erasing; pens(); }); button('Clear drawing', $('#draw'), () => { blank(); P.shoot(); }); function pens() { for (const [b, n] of inkEls) press(b, !erasing && n === ink); press(eraseB, erasing); } pens();

P = createPhoto({ fixed: saved, yours: !saved, more: saved ? {} : { draw: ['Draw', (g) => g.drawImage(pad.canvas, 0, 0), stroke] }, say, onSource(k) { $('#draw').hidden = k !== 'draw'; tabs.moved(); }, onPatch(i) { net.patch = i; net.peek = i >= 0 && i !== P.kept; net.send(); }, veil: () => N.veil(P.patch, like?.(P.patch)),
  onShoot() { if (saved) { like = null; net.E.get(P.source === 'groceries' ? 'g' + P.tile : P.source).then((ok) => { if (ok) { stamp++; wake(); } }).catch((e) => { console.error(e); $('#hint').textContent = 'That did not load. Try again.'; }); return; } eye.drawImage(P.big.canvas, 0, 0, 224, 224); rgba = eye.getImageData(0, 0, 224, 224).data; stamp++; if (!P.live) like = null; } });
const slow = button('Slow motion', $('#extra'), () => { net.slow = !net.slow; press(slow, net.slow); stamp++; wake(); }); slow.hidden = saved;
async function settled() { if (saved) { like = belongs(net.E.rows(), 768); paint(); return; } const key = stamp, a = net.E.floats(await net.E.read(net.E.fin)); if (key !== stamp && !P.live) return; like = belongs(a, 768, 196, 5); paint(); }

// ------------------------------------------------------------ the original, or the one trained further
let model = 'original', ran = 'original', turn = Promise.resolve(); const trained = () => model !== 'original';
const setModel = choice($('#models'), [['original', 'Original'], ...(own ? [[own.key, own.label]] : [])], (m) => { model = m; tuned(); tabs.reload(); turn = turn.then(async () => { const goal = model; if (goal === ran) return; await net.model(goal === 'original' ? null : own.weights, own?.usual && goal !== 'original' ? own.usual : null); ran = goal; like = null; stamp++; wake(); }).catch((e) => { console.error(e); model = ran; setModel(model); tuned(); $('#hint').textContent = 'That model did not load. Try again.'; }); });
const tuned = () => { $('#tuned').textContent = trained() ? own.about : ''; }; setModel(model); $('#model').hidden = !own;
const tabs = createTabs(s, device, format, { name: 'DINOv3', dir: (k) => { setTimeout(tuned, 0); return k === 'groceries' && trained() ? own.groceries : k; }, shelf: () => (trained() ? own.key : 'dino'), photo: () => P.source, pick: (k) => P.use(k, undefined, true), onView: () => tuned(),
  live: saved ? null : { groups: createLiveGroups(net.E, { key: () => [model, N.cuts.any() ? `${net.cutNo}` : ''], ready: () => turn.then(() => N.cuts.ready()) }), off: () => (N.cuts.any() ? N.cuts.list() : ''), same: (k) => !trained() || k === 'groceries', hold() { if (P.live) P.snap(); } },
  about: { network: 'DINOv3 learned from pictures alone, without words. ' + (saved ? 'The photo goes in on the left and passes through 12 blocks. This is a saved run of the real model: your graphics card cannot run it live.' : 'It runs live on your GPU: the photo goes in on the left and passes through 12 blocks.'), groups: 'Each dot is one patch of the photo. Patches DINOv3 sees as alike sit together and share a colour.', shelf: '64 products, placed by what DINOv3 finds alike.' } });
keys(tabs, s, { arrow: N.arrow, escape() { N.picked() ? N.pin(null) : P.kept >= 0 ? P.drop() : N.escape(); } });

const first = tabs.first.photo ?? 'moon'; if (saved) await net.E.early(first === 'groceries' ? 'g45' : first, bar).catch(console.error); document.body.classList.remove('loading'); await P.use(first); tabs.to(tabs.first.view); let working = true;
s.run((dt, pass, m, proj, enc) => { if (P.live) P.shoot(); working = N.step(dt, enc, () => (rgba || (saved && stamp)) && { key: P.live ? 'live' : stamp, live: P.live, done: settled, feed(E, tex) { device.queue.copyExternalImageToTexture({ source: P.big.canvas }, { texture: tex }, [SHOW, SHOW]); if (!saved) E.input(rgba); } }); const p = pass(); if (tabs.view === 'network') N.draw(p, m, proj, dt); p.end(); }, () => working || P.live);
expose({ kind: 'dino', nets: [net], use: (k, i) => P.use(k, i), seen: () => like });
