// Growing cells: page logic around the automaton in nca.js.
import { Vector3, Vector4 } from './space.js?v=2';
import { resting, still } from './rest.js?v=1';
import { createRig } from './rig.js?v=10';
import { createAutomaton, G, CH, HID, SP, SHEETS } from './nca.js?v=6';
import { $, button, press, count, fatal, stop, nav, card as graphics, room, label } from './stage.js?v=30';
nav(); const device = await graphics();
const canvas = $('#gl'), ctx = canvas.getContext('webgpu'), format = navigator.gpu.getPreferredCanvasFormat(); ctx.configure({ device, format, alphaMode: 'opaque' });
const nca = await createAutomaton(device, format);
let W = 1, H = 1, ms = null, narrow = false, running = true, planting = false, pin = -1, over = -1, mouse = null, debt = 0, last = performance.now(), rule = '';

// ------------------------------------------------------------ the picture: drag wipes, click picks a cell
const ray = new Vector3();
function aim(x, y) {      // cell coordinates under the pointer, or null
  if (nca.place[3] < .5) return null; const p = rig.cam.position; ray.set(x / W * 2 - 1, 1 - y / H * 2, .5).unproject(rig.cam).sub(p); const t = (nca.place[0] - p.x) / ray.x; if (!(t > 0)) return null;
  const i = (p.z + ray.z * t) / SP + G / 2, j = G / 2 - (p.y + ray.y * t) / SP; return i >= 0 && j >= 0 && i < G && j < G ? [i, j] : null;
}
const radius = () => +$('#brush').value, id = (c) => (c[1] | 0) * G + (c[0] | 0);
let wiping = null;
const begin = (c, e) => { wiping = { c, x: e.clientX, y: e.clientY, far: false }; };
const drag = (c, e) => { if (!wiping) return; if (!wiping.far && Math.hypot(e.clientX - wiping.x, e.clientY - wiping.y) < 5) return; wiping.far = true; if (c) { if (!planting) nca.wipe(...(wiping.c ?? c), ...c, radius()); } wiping.c = c; };
const end = () => { if (!wiping) return; const w = wiping; wiping = null; if (w.far || !w.c) return; if (planting) nca.plant(Math.floor(w.c[0]) , Math.floor(w.c[1])); else setPin(id(w.c) === pin ? -1 : id(w.c)); };
canvas.addEventListener('pointerdown', (e) => { if (e.button || e.shiftKey || rig.busy()) return; const c = aim(e.clientX, e.clientY); if (!c) return; e.stopImmediatePropagation(); canvas.setPointerCapture(e.pointerId); canvas.focus({ preventScroll: true }); begin(c, e); });
canvas.addEventListener('pointermove', (e) => { if (!wiping) return; e.stopImmediatePropagation(); drag(aim(e.clientX, e.clientY), e); });
for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, (e) => { if (!wiping) return; e.stopImmediatePropagation(); if (n === 'pointerup') end(); else wiping = null; });
const card = $('#card'), flat = (e) => { const r = card.getBoundingClientRect(), i = (e.clientX - r.left) / r.width * G, j = (e.clientY - r.top) / r.height * G; return i >= 0 && j >= 0 && i < G && j < G ? [i, j] : null; };
card.addEventListener('pointerdown', (e) => { if (e.button) return; card.setPointerCapture(e.pointerId); begin(flat(e), e); });
card.addEventListener('pointermove', (e) => { const c = flat(e); over = c ? id(c) : -1; drag(c, e); }); card.addEventListener('pointerup', end); card.addEventListener('pointercancel', () => { wiping = null; }); card.addEventListener('pointerleave', () => { over = -1; });

// ------------------------------------------------------------ camera
const poses = () => { const k = narrow ? 1.6 : 1, one = nca.solo.size === 1 ? nca.place[[...nca.solo][0] * 4] : null; return one !== null
  ? { angle: { x: one, y: -.25, z: .2, yaw: Math.PI / 2 - .12, pitch: .06, dist: 10.5 * k }, front: { x: one, y: -.25, z: 0, yaw: Math.PI / 2, pitch: 0, dist: 10.5 * k }, side: { x: one, y: 0, z: 0, yaw: 0, pitch: 0, dist: 10.5 * k }, top: { x: one, y: 0, z: 0, yaw: 0, pitch: 1.5, dist: 10.5 * k } }
  : { angle: { x: 3.9, y: -.3, z: 0, yaw: .86, pitch: .17, dist: 16.5 * k }, front: { x: 3, y: -.35, z: 0, yaw: Math.PI / 2, pitch: 0, dist: 14 * k }, side: { x: 5.6, y: -.6, z: 0, yaw: 0, pitch: .04, dist: 19 * k }, top: { x: 5.6, y: 0, z: .8, yaw: 0, pitch: 1.5, dist: 19 * k } }; };
const spot = (n) => ({ x: nca.place[0], y: (39.5 - ((n / G) | 0)) * SP, z: (n % G - 39.5) * SP });
const focus = () => { const n = pin >= 0 ? pin : over; n >= 0 ? rig.go({ ...spot(n), dist: 3.2 }) : rig.go(poses().angle); };
const rig = createRig(canvas, { hover(x, y) { mouse = x < 0 ? null : [x, y]; if (!mouse) over = -1; }, click() { setPin(-1); }, focus });
for (const [k, t] of [['angle', 'Reset view'], ['front', 'Front'], ['side', 'Side'], ['top', 'Top']]) button(t, $('#cams'), () => rig.go(poses()[k]));
function resize() { W = innerWidth; H = innerHeight; narrow = W < 820; const d = Math.min(devicePixelRatio, 2, Math.sqrt(5.2e6 / (W * H))); canvas.width = Math.round(W * d); canvas.height = Math.round(H * d); ms?.destroy(); ms = device.createTexture({ size: [canvas.width, canvas.height], format, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT }); fit(); }
const fit = () => rig.size(W, H, narrow ? null : room([1.05, .7, -.02, .02], W, H)); addEventListener('resize', resize); resize(); rig.go(poses().angle, true); document.fonts.ready.then(fit);

// ------------------------------------------------------------ buttons
const rules = [['earth', 'Earth'], ['astronaut', 'Spacewalk'], ['groceries', 'Groceries']], ruleEls = {};
async function choose(k) { rule = k; for (const r in ruleEls) press(ruleEls[r], r === k); await nca.use(k); if (rule !== k) return nca.use(rule); nca.restart(); setRun(true); }
for (const [k, t] of rules) ruleEls[k] = button(t, $('#src'), () => choose(k).catch(() => fatal('This picture could not be loaded.')));
const setRun = (on) => { running = on; debt = 0; runEl.textContent = on ? 'Pause' : 'Play'; };
button('Start over', $('#run'), () => { nca.restart(); setRun(true); }); const runEl = button('Pause', $('#run'), () => setRun(!running)); button('One step', $('#run'), () => { setRun(false); nca.step(); });
button('Cut in half', $('#harm'), () => { for (let j = 0; j <= G; j += 4) nca.wipe(60, j, 60, j, 20); nca.wipe(60, 0, 60, G, 20); nca.wipe(80, 0, 80, G, 20); }); button('Punch a hole', $('#harm'), () => nca.wipe(40, 40, 40, 40, 14)); button('Wipe all', $('#harm'), () => nca.clear());
const plantEl = button('Plant a cell', $('#harm'), () => { planting = !planting; press(plantEl, planting); hint(); }); press(plantEl, false);
$('#turn').oninput = (e) => { nca.turn = e.target.value * Math.PI / 180; }; $('#turn').onchange = () => { nca.restart(); setRun(true); };
const hint = () => { $('#hint').textContent = planting ? 'Click the picture to plant a new cell.' : 'Drag across the picture to wipe part of it away. Click a cell to look inside it.'; }; hint();
const sheetEls = []; const solo = (s, add) => { const a = nca.solo; if (s < 0) a.clear(); else if (add) { a.has(s) ? a.delete(s) : a.add(s); } else if (a.size === 1 && a.has(s)) a.clear(); else { a.clear(); a.add(s); } sheetEls.forEach((b, i) => press(b, i ? a.has(i - 1) : !a.size)); rig.go(poses().angle); };
for (let s = -1; s < SHEETS; s++) sheetEls.push(button(s < 0 ? 'All' : s === 0 ? 'Picture' : s === 1 ? 'Alive' : String(s - 1), $('#sheets'), (e) => solo(s, e.shiftKey))); press(sheetEls[0], true);
button('Fly there', $('#acts'), focus); button('Close', $('#acts'), () => setPin(-1));
function setPin(n) { pin = n; $('#pick').hidden = n < 0; }
addEventListener('keydown', (e) => { if (e.target.tagName === 'INPUT') return; if (e.key === 'Escape') setPin(-1); if (e.key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); setRun(!running); } });

// ------------------------------------------------------------ labels and readouts
const tags = Array.from({ length: SHEETS }, (_, s) => { const b = button(s === 0 ? 'Picture' : s === 1 ? 'Alive' : String(s - 1), $('#labels'), () => solo(s)); b.tabIndex = -1; return b; }), v4 = new Vector4();
const onScreen = (x, y, z) => { v4.set(x, y, z, 1).applyMatrix4(rig.matrix); return v4.w > .2 ? [(v4.x / v4.w + 1) / 2 * W, (1 - v4.y / v4.w) / 2 * H] : null; };
const putLabels = () => label(tags.map((b, s) => [b, () => (nca.place[s * 4 + 3] > .5 ? [nca.place[s * 4], -2.35, 0] : null)]), onScreen);
const flatCtx = $('#view').getContext('2d'), img = flatCtx.createImageData(G, G), brain = $('#brain'), bc = brain.getContext('2d');
function readout() {
  const x = nca.state, d = img.data; let n = 0;
  for (let i = 0; i < G * G; i++) { if (x[i * CH + 3] > .1) n++; for (let c = 0; c < 3; c++) d[i * 4 + c] = Math.max(0, x[i * CH + c]) * 255; d[i * 4 + 3] = 255; } flatCtx.putImageData(img, 0, 0);
  $('#stage').textContent = `Step ${count(nca.steps)}`; $('#what').textContent = n === 0 ? 'No living cells' : n === 1 ? '1 living cell' : `${count(n)} living cells`;
  const s = pin >= 0 ? pin : over; $('#sel').style.display = s >= 0 ? 'block' : 'none'; if (s >= 0) { $('#sel').style.left = `${s % G / G * 100}%`; $('#sel').style.top = `${((s / G) | 0) / G * 100}%`; } if (pin >= 0) inside(pin);
}
const colour = (v, k = 1) => { const l = Math.min(1, Math.abs(v) * k), a = .12 + .88 * l; return v < 0 ? `rgba(110,165,255,${a})` : `rgba(245,196,81,${a})`; };
function inside(n) {      // one cell's network, live: what it sees, its 128 neurons, and the change it decides on
  const t = nca.think(n), w = brain.clientWidth, h = brain.clientHeight, r = Math.min(devicePixelRatio, 2); if (brain.width !== Math.round(w * r)) { brain.width = Math.round(w * r); brain.height = Math.round(h * r); } bc.setTransform(r, 0, 0, r, 0, 0); bc.clearRect(0, 0, w, h);
  const u = w / 480, top = 24 * u, bot = h - 4 * u, dot = (x, y, v, k, s) => { bc.fillStyle = colour(v, k); bc.beginPath(); bc.arc(x, y, s, 0, 7); bc.fill(); }, pos = [[], [], []]; const peak = Math.max(...t.fire, .05), W2 = HID * CH * 3 + HID;
  for (let c = 0; c < 48; c++) pos[0].push([14 * u + (c % 3) * 20 * u, top + ((c / 3 | 0) + .5) * (bot - top) / 16]); for (let k = 0; k < HID; k++) pos[1].push([(190 + (k % 8) * 14) * u, top + ((k >> 3) + .5) * (bot - top) / 16]); for (let c = 0; c < CH; c++) pos[2].push([w - 20 * u, top + (c + .5) * (bot - top) / 16]);
  const out = new Float32Array(CH), lines = []; for (let k = 0; k < HID; k++) if (t.fire[k] > 0) { for (let c = 0; c < CH; c++) { const v = nca.weights[W2 + c * HID + k] * t.fire[k]; out[c] += v; lines.push([1, k, 2, c, v]); } for (let c = 0; c < 48; c++) lines.push([0, c, 1, k, nca.weights[k * 48 + c] * t.seen[c]]); }
  for (const from of [0, 1]) { const l = lines.filter((e) => e[0] === from).sort((a, b) => Math.abs(b[4]) - Math.abs(a[4])).slice(0, 110), m = Math.abs(l[0]?.[4] ?? 1) || 1; bc.lineWidth = u; for (const [a, i, b, j, v] of l) { const [p, q] = [pos[a][i], pos[b][j]], f = Math.abs(v) / m; bc.strokeStyle = v < 0 ? `rgba(110,165,255,${.06 + .6 * f})` : `rgba(245,196,81,${.06 + .6 * f})`; bc.beginPath(); bc.moveTo(...p); bc.bezierCurveTo((p[0] + q[0]) / 2, p[1], (p[0] + q[0]) / 2, q[1], ...q); bc.stroke(); } }
  const om = Math.max(...out.map(Math.abs), 1e-4); pos[0].forEach((p, c) => dot(...p, t.seen[c], 1.5, 4.2 * u)); pos[1].forEach((p, k) => dot(...p, t.fire[k], 1 / peak, 4.2 * u)); pos[2].forEach((p, c) => dot(...p, out[c], 1 / om, 5.4 * u));
  bc.fillStyle = 'rgba(242,241,236,.78)'; bc.font = `${12 * u}px Inter, sans-serif`; bc.textAlign = 'left'; bc.fillText('What it sees', 4 * u, 12 * u); bc.textAlign = 'center'; bc.fillText('128 neurons', 239 * u, 12 * u); bc.textAlign = 'right'; bc.fillText('Change', w - 6 * u, 12 * u);
  const live = t.own[3] > .1; $('#pick b').textContent = live ? 'Inside this cell' : 'An empty cell'; $('#pick p').textContent = live ? `${t.fire.filter((v) => v > 0).length} of 128 neurons are firing. All cells have the same network; only what they see differs.` : 'Nothing lives here right now.';
}

// ------------------------------------------------------------ loop
const rate = () => Math.round(2 * Math.pow(90, $('#speed').value / 100));      // 2 to 180 steps a second
function frame(now) {
  if (running && still() > 60) setRun(false);      // nobody has touched the page for a minute: stop growing
  if (resting(running)) { last = now; requestAnimationFrame(frame); return; }
  const dt = Math.min((now - last) / 1000, .05); last = now; const m = rig.update(dt); if (running) { debt += dt * rate(); while (debt >= 1) { nca.step(); debt--; } } nca.ease(1 - Math.exp(-dt * (rate() < 12 ? 10 : 24)));
  if (mouse && !rig.busy()) { const c = aim(...mouse); over = c ? id(c) : -1; } canvas.classList.toggle('hit', over >= 0); nca.cell = pin >= 0 ? pin : -1;
  const enc = device.createCommandEncoder(), pass = enc.beginRenderPass({ colorAttachments: [{ view: ms.createView(), resolveTarget: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'discard', clearValue: [.0235, .0275, .0314, 1] }] });
  nca.draw(pass, m, rig.cam.projectionMatrix.elements, canvas.width, canvas.height, dt, pin >= 0 ? 1 : 0, rig.cam.position.x > nca.place[0]); pass.end(); device.queue.submit([enc.finish()]); putLabels(); nca.read().then((ok) => ok && readout()); requestAnimationFrame(frame);
}
try { await choose('earth'); } catch { stop('The cells could not be loaded.'); }
if (new URLSearchParams(location.search).has('test')) { const w = await nca.test(); console.log('largest difference from PyTorch after 20 steps', w); window.worst = w; nca.restart(); }
document.body.classList.remove('loading'); requestAnimationFrame(frame);
