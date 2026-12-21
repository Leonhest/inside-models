// ResNet-50: no attention, only small filters. Every small picture is one feature, drawn where in the photo it fires.
import { $, button, press, count, stop, nav, card, stage } from './stage.js?v=17';
import { wake } from './rest.js?v=1';
import { createResnet, BLOCKS } from './resnet.js?v=3';
import { createPhoto, belongs, flat, clamp, HINT } from './photo.js?v=2';
import { createTabs, keys } from './tabs.js?v=5';
nav(); const device = await card((a) => ({ requiredLimits: { maxStorageBufferBindingSize: Math.min(a.limits.maxStorageBufferBindingSize, 2 ** 28), maxComputeWorkgroupsPerDimension: 65535 } })), format = navigator.gpu.getPreferredCanvasFormat();
let net; try { net = await createResnet(device, format, (v) => $('#bar').style.setProperty('--p', `${v * 100}%`)); } catch (e) { console.error(e); stop('The model could not be loaded.'); }
const solo = new Set(), HEADS = ['Edges and colours', 'Textures and patterns', 'Parts of things', 'Whole things'];
const poses = (s) => { const k = s.wide(); if (solo.size === 1) { const i = [...solo][0], z = BLOCKS[i].size / 4.6, p = { x: BLOCKS[i].x, y: -.75 * z, z: 0 }; return { angle: { ...p, yaw: Math.PI / 2 - .1, pitch: .05, dist: 13.2 * k * z }, front: { ...p, yaw: Math.PI / 2, pitch: 0, dist: 13.2 * k * z }, side: { ...p, yaw: 0, pitch: 0, dist: 13.2 * k }, top: { ...p, yaw: 0, pitch: 1.5, dist: 13.2 * k } }; }
  return { angle: { x: 8.5, y: -.6, z: 0, yaw: .72, pitch: .17, dist: 23.5 * k }, front: { x: 6, y: -.5, z: 0, yaw: Math.PI / 2, pitch: 0, dist: 19 * k }, side: { x: 9.5, y: -.8, z: 0, yaw: 0, pitch: 0, dist: 26 * k }, top: { x: 9.5, y: 0, z: 1, yaw: 0, pitch: 1.5, dist: 26 * k } }; };
let onPic = false, P; const place = (h) => { const b = BLOCKS[h.b]; return { x: net.shown[h.b].x, y: (.5 - ((h.ch / b.cols | 0) + .5) / b.rows) * b.size * b.rows / b.cols, z: ((h.ch % b.cols + .5) / b.cols - .5) * b.size }; };
const s = stage(device, format, { poses, hover(m) { if (m) return; look(null); if (onPic) { onPic = false; P.point(-1); } }, click() { if (onPic) P.keep(P.patch); else pin(net.alone ? null : net.hover); }, focus() { const h = net.pin ?? net.hover; h ? s.rig.go({ ...place(h), dist: 1.6 * [1, .7, .5, .35][BLOCKS[h.b].st] + .4 }) : s.home(); } });
function aim([px, py]) { let best = null, near = 1e9; net.shown.forEach((b, i) => { if (b.a < .5) return; const q = s.meet(px, py, b.x); if (!q) return; const { size, cols, rows, ch } = BLOCKS[i], u = (q[0] / size + .5) * cols, v = (.5 - q[1] / (size * rows / cols)) * rows; if (u < 0 || v < 0 || u >= cols || v >= rows) return; const c = (v | 0) * cols + (u | 0), d = Math.abs(b.x - s.rig.cam.position.x); if (c < ch && d < near) { near = d; best = { b: i, ch: c }; } }); return best; }

// the patch of the photo in the scene, when its front faces you
const picture = () => { const x = net.photo.x; if (s.rig.cam.position.x >= x || solo.size) return -1; const q = s.meet(...s.mouse, x); if (!q) return -1; const u = q[0] / 2.6 + .5, v = .5 - q[1] / 2.6; return u < 0 || v < 0 || u >= 1 || v >= 1 ? -1 : (v * 14 | 0) * 14 + (u * 14 | 0); };

// ------------------------------------------------------------ the photo
const eye = flat(224, { willReadFrequently: true }), big = new OffscreenCanvas(512, 512), bc = big.getContext('2d'); bc.imageSmoothingQuality = 'high'; let busy = false, dirty = false, scores = null, heat = null, like = null;
const what = () => net.hover ?? (P.patch >= 0 ? null : net.pin), say = () => { const h = net.hover; $('#hint').textContent = h ? `${title(h)}. Bright patches make it fire. Click to keep it.` : P.hint() ?? (P.patch >= 0 ? 'Bright: what ResNet thinks belongs with this patch. The walls show the features it fires.' : HINT); };
P = createPhoto({ say: () => P && say(), onSource: () => tabs.moved(), onPatch(i) { net.patch = i; feature(); }, onShoot() { dirty = true; }, veil: () => (what() ? heat : P.patch >= 0 ? like?.(P.patch) : null) });
async function think() { if (busy || !dirty) return; busy = true; dirty = false; bc.drawImage(P.big.canvas, 0, 0, 512, 512); eye.drawImage(P.big.canvas, 0, 0, 224, 224); try { const y = await net.run(eye.getImageData(0, 0, 224, 224).data, big); let m = -1e9, t = 0; for (const v of y) m = Math.max(m, v); scores = y.map((v) => Math.exp(v - m)); for (const v of scores) t += v; scores = scores.map((v) => v / t); guesses(); like = belongs(await net.late(), 1024); await feature(); } finally { busy = false; wake(); } }
function guesses() { const top = [...scores.keys()].sort((a, b) => scores[b] - scores[a]).slice(0, 5); $('#guess').innerHTML = ''; for (const i of top) { const r = document.createElement('div'), n = document.createElement('span'), v = document.createElement('em'), b = document.createElement('i'); n.textContent = net.names[i]; v.textContent = scores[i] < .005 ? 'under 1 %' : `${Math.round(scores[i] * 100)} %`; b.style.width = `${scores[i] * 100}%`; r.append(n, v, b); $('#guess').append(r); } }

// ------------------------------------------------------------ one feature: where in the photo it fires
const title = (h) => `Block ${h.b + 1}, feature ${count(h.ch + 1)}`; let asked = 0; async function feature() { const h = what(), id = ++asked; if (h) { const m = await net.map(h.b, h.ch); if (id !== asked) return; heat = m.map((v) => clamp(v / net.level[h.b][h.ch])); } else heat = null; P.paint(); say(); wake(); }
function look(h) { const a = net.hover; if (a?.b === h?.b && a?.ch === h?.ch) return; net.hover = h; s.canvas.classList.toggle('hit', !!h || onPic); feature(); }
function pin(h) { net.pin = h && !(net.pin?.b === h.b && net.pin?.ch === h.ch) ? h : null; net.alone = false; panel(); feature(); }
function panel() { const h = net.pin; $('#pick').hidden = !h; if (!h) return; $('#pick b').textContent = title(h); $('#pick p').textContent = `One of ${count(BLOCKS[h.b].ch)} features in this block. Change the photo to see what else makes it fire.`; press(tAlone, net.alone); press(tBlock, solo.size === 1 && solo.has(h.b)); }
const tAlone = button('Only this', $('#tools'), () => { net.alone = !net.alone; panel(); wake(); }), tBlock = button('Only its block', $('#tools'), () => only(net.pin.b)); button('Fly to', $('#tools'), () => s.rig.go({ ...place(net.pin), dist: 2 * [1, .7, .5, .35][BLOCKS[net.pin.b].st] })); button('Clear', $('#tools'), () => pin(null));

// ------------------------------------------------------------ controls
const blockEls = []; function only(i, add) { const was = solo.size === 1; if (i < 0) solo.clear(); else if (add) { solo.has(i) ? solo.delete(i) : solo.add(i); } else if (solo.size === 1 && solo.has(i)) solo.clear(); else { solo.clear(); solo.add(i); } blockEls.forEach((b, k) => press(b, k ? solo.has(k - 1) : !solo.size)); $('#cut').hidden = solo.size !== 1; cuts(); s.home(); panel(); wake(); }
for (let i = -1; i < 16; i++) blockEls.push(button(i < 0 ? 'All' : String(i + 1), $('#blocks'), (e) => only(i, e.shiftKey || e.metaKey || e.ctrlKey))); press(blockEls[0], true);
const noSkip = button('Cut every shortcut', $('#whole'), () => { const on = !net.gain.every((g) => !g[1]); net.gain.forEach((g) => { g[1] = on ? 0 : 1; }); cuts(); dirty = true; }), cutOne = button('Cut its shortcut', $('#cut'), () => { const g = net.gain[[...solo][0]]; g[1] = 1 - g[1]; cuts(); dirty = true; }), dropOne = button('Switch off this block', $('#cut'), () => { const g = net.gain[[...solo][0]]; g[0] = 1 - g[0]; cuts(); dirty = true; }), repair = button('Put it all back', $('#whole'), () => { net.gain.forEach((g) => { g[0] = g[1] = 1; }); cuts(); dirty = true; });
function cuts() { press(noSkip, net.gain.every((g) => !g[1])); repair.hidden = net.gain.every((g) => g[0] && g[1]); if (solo.size === 1) { const g = net.gain[[...solo][0]]; press(cutOne, !g[1]); press(dropOne, !g[0]); } blockEls.forEach((b, k) => b.classList.toggle('broken', k > 0 && (!net.gain[k - 1][0] || !net.gain[k - 1][1]))); } cuts();

s.tag('Photo', () => net.photo.a > .5 ? [net.photo.x, -1.55, 0] : null); BLOCKS.forEach((b, i) => s.tag(String(i + 1), () => net.shown[i].a > .5 ? [net.shown[i].x, -b.size * b.rows / b.cols / 2 - .2, 0] : null, (e) => only(i, e.shiftKey))); [0, 3, 7, 13].forEach((f, st) => s.tag(HEADS[st], () => solo.size || s.narrow ? null : [(BLOCKS[f].x + BLOCKS[[2, 6, 12, 15][st]].x) / 2, BLOCKS[f].size / 2 + .55, 0]));
const tabs = createTabs(s, device, format, { name: 'ResNet', dir: (k) => `group/resnet/${k}`, shelf: () => 'resnet', photo: () => P.source, pick: (k) => P.use(k),
  about: { network: 'ResNet learned from 1.3 million photos with labels. It has no attention: each wall is one block, and every small picture on it shows where one feature fires. It runs live on your GPU.', groups: 'Each dot is one patch of the photo. Patches ResNet sees as alike sit together and share a colour.', shelf: '64 products, placed by what ResNet finds alike. It was not trained on them.' } });
keys(tabs, s, { arrow(d) { const l = solo.size === 1 ? [...solo][0] : -1, to = clamp(l < 0 ? (d > 0 ? 0 : 15) : l + d, 0, 15); if (to !== l) only(to); }, escape() { if (net.pin) pin(null); else if (P.kept >= 0) P.drop(); else if (solo.size) only(-1); } });

// ------------------------------------------------------------ loop
if (new URLSearchParams(location.search).has('test')) { window.worst = await net.test(); console.log('largest difference from PyTorch', window.worst); }
document.body.classList.remove('loading'); await P.use(tabs.first.photo ?? 'moon'); tabs.to(tabs.first.view);
s.run((dt, pass, m) => { if (P.live && !busy) P.shoot(); think();
  const e = 1 - Math.exp(-dt * 7); net.shown.forEach((b, i) => { b.a += ((!solo.size || solo.has(i) ? 1 : 0) - b.a) * e; }); net.photo.a += ((solo.size ? 0 : 1) - net.photo.a) * e; net.ease(1 - Math.exp(-dt * 8));
  if (s.mouse && !s.rig.busy() && s.moved()) { const i = picture(); if (i >= 0) { look(null); onPic = true; s.canvas.classList.add('hit'); P.point(i); } else { if (onPic) { onPic = false; P.point(-1); } look(net.alone ? null : aim(s.mouse)); } }
  const p = pass(); if (tabs.view === 'network') net.draw(p, m, s.rig.cam.position.x); p.end();
}, () => P.live || busy || dirty);
