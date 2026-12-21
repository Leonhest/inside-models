// DINOv3, running live. The original from Meta, or on your own computer one trained further from it (js/own.js).
import { $, button, press, choice, stop, nav, card } from './stage.js?v=18';
import { own } from './own.js';
import { wake } from './rest.js?v=1';
import { createNetwork } from './network.js?v=29';
import { createNets } from './nets.js?v=25';
import { createPhoto, belongs, flat, SHOW, HINT } from './photo.js?v=5';
import { createLiveGroups } from './livegroups.js?v=8';
import { createTabs, keys } from './tabs.js?v=12';
nav(); const device = await card((a) => { if (!a.features.has('shader-f16')) stop('This graphics card cannot run the model here.'); return { requiredFeatures: ['shader-f16'] }; }), format = navigator.gpu.getPreferredCanvasFormat();
let net; try { net = await createNetwork(device, format, (v) => $('#bar').style.setProperty('--p', `${v * 100}%`)); } catch (e) { console.error(e); stop('The model could not be loaded.'); }

let P, like = null, stamp = 0, rgba = null; const eye = flat(224, { willReadFrequently: true });
const paint = () => P?.source && P.paint(), say = () => { $('#hint').textContent = N.hint() ?? P.hint() ?? (P.source === 'draw' ? 'Draw on the square and watch the network react.' : P.patch >= 0 ? 'Bright: what DINOv3 thinks belongs with this patch.' : N.cutText() ?? HINT); };
const N = createNets(device, format, [net], { info: [['DINOv3', '']], mid: [8.4, 8, 10.2], far: [0, 23], paint, say: () => P && say(), onPatch: (i) => P.point(i), onKeep: () => P.keep(P.patch), parts: ['where each of a block’s 12 heads looks', '3 072 per block, brighter when they fire more than usual'] }), { s } = N;

// ------------------------------------------------------------ drawing
const pad = flat(SHOW), PAPER = '#e9e7e0', INKS = { Black: '#14130f', White: '#ffffff', Red: '#d3271f', Orange: '#ee7d1b', Yellow: '#f6cf2b', Green: '#2f9440', Blue: '#2460cf', Purple: '#7b3fa8', Brown: '#7a4a26' }; let ink = 'Black', erasing = false;
const blank = () => { pad.fillStyle = PAPER; pad.fillRect(0, 0, SHOW, SHOW); }; blank(); const stroke = (a, b) => { pad.strokeStyle = erasing ? PAPER : INKS[ink]; pad.lineWidth = SHOW * (erasing ? .1 : .04); pad.lineCap = 'round'; pad.beginPath(); pad.moveTo(a[0] * SHOW, a[1] * SHOW); pad.lineTo(b[0] * SHOW + .01, b[1] * SHOW); pad.stroke(); };
const inkEls = Object.entries(INKS).map(([n, c]) => { const b = button('', $('#draw'), () => { ink = n; erasing = false; pens(); }); b.className = 'ink'; b.style.setProperty('--ink', c); b.title = n; b.setAttribute('aria-label', n); return [b, n]; }), eraseB = button('Erase', $('#draw'), () => { erasing = !erasing; pens(); }); button('Clear drawing', $('#draw'), () => { blank(); P.shoot(); }); function pens() { for (const [b, n] of inkEls) press(b, !erasing && n === ink); press(eraseB, erasing); } pens();

P = createPhoto({ yours: true, more: { draw: ['Draw', (g) => g.drawImage(pad.canvas, 0, 0), stroke] }, say, onSource(k) { $('#draw').hidden = k !== 'draw'; tabs.moved(); }, onPatch(i) { net.patch = i; net.peek = i >= 0 && i !== P.kept; net.send(); }, veil: () => N.veil(P.patch, like?.(P.patch)),
  onShoot() { eye.drawImage(P.big.canvas, 0, 0, 224, 224); rgba = eye.getImageData(0, 0, 224, 224).data; stamp++; if (!P.live) like = null; } });
const slow = button('Slow motion', $('#extra'), () => { net.slow = !net.slow; press(slow, net.slow); stamp++; wake(); });
async function settled() { const key = stamp, a = net.E.floats(await net.E.read(net.E.fin)); if (key !== stamp && !P.live) return; like = belongs(a, 768, 196, 5); paint(); }

// ------------------------------------------------------------ the original, or the one trained further
let model = 'original', ran = 'original', turn = Promise.resolve(); const trained = () => model !== 'original';
const setModel = choice($('#models'), [['original', 'Original'], ...(own ? [[own.key, own.label]] : [])], (m) => { model = m; tuned(); tabs.reload(); turn = turn.then(async () => { const goal = model; if (goal === ran) return; await net.model(goal === 'original' ? null : own.weights, own?.usual && goal !== 'original' ? own.usual : null); ran = goal; like = null; stamp++; wake(); }).catch((e) => { console.error(e); model = ran; setModel(model); tuned(); $('#hint').textContent = 'That model did not load. Try again.'; }); });
const tuned = () => { $('#tuned').textContent = trained() ? own.about : ''; }; setModel(model); $('#model').hidden = !own;
const tabs = createTabs(s, device, format, { name: 'DINOv3', dir: (k) => { setTimeout(tuned, 0); return k === 'groceries' && trained() ? own.groceries : k; }, shelf: () => (trained() ? own.key : 'dino'), photo: () => P.source, pick: (k) => P.use(k, undefined, true), onView: () => tuned(),
  live: { groups: createLiveGroups(net.E, { key: () => [model, N.cuts.any() ? `${net.cutNo}` : ''], ready: () => turn.then(() => N.cuts.ready()) }), off: () => (N.cuts.any() ? N.cuts.list() : ''), same: (k) => !trained() || k === 'groceries', hold() { if (P.live) P.snap(); } },
  about: { network: 'DINOv3 learned from pictures alone, without words. It runs live on your GPU: the photo goes in on the left and passes through 12 blocks.', groups: 'Each dot is one patch of the photo. Patches DINOv3 sees as alike sit together and share a colour.', shelf: '64 products, placed by what DINOv3 finds alike.' } });
keys(tabs, s, { arrow: N.arrow, escape() { N.picked() ? N.pin(null) : P.kept >= 0 ? P.drop() : N.escape(); } });

document.body.classList.remove('loading'); await P.use(tabs.first.photo ?? 'moon'); tabs.to(tabs.first.view); let working = true;
s.run((dt, pass, m, proj, enc) => { if (P.live) P.shoot(); working = N.step(dt, enc, () => rgba && { key: P.live ? 'live' : stamp, live: P.live, done: settled, feed(E, tex) { device.queue.copyExternalImageToTexture({ source: P.big.canvas }, { texture: tex }, [SHOW, SHOW]); E.input(rgba); } }); const p = pass(); if (tabs.view === 'network') N.draw(p, m, proj, dt); p.end(); }, () => working || P.live);
