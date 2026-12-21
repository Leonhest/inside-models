import { $, button, press, choice, count, stop, nav, card, stage } from './stage.js?v=30';
import { createFlow, N, LONG, WID } from './flow.js?v=6';
nav(); const device = await card(), format = navigator.gpu.getPreferredCanvasFormat(); let f; try { f = await createFlow(device, format); } catch (e) { console.error(e); stop('The network could not be loaded.'); }
const KINDS = [[0, 'Earth'], [1, 'Spacewalk'], [2, 'Moon'], [3, 'Groceries']], VIEW = 2.6; let time = 0, playing = true, spot = null, pin = null, dot = -1, onCard = false, stale = true;
const poses = (s) => { const k = s.wide(), x = time * LONG; return { angle: { x: 5.1, y: -.75, z: 0, yaw: .62, pitch: .16, dist: 19.5 * k }, front: { x, y: -.4, z: 0, yaw: Math.PI / 2, pitch: 0, dist: 12 * k }, side: { x: 5, y: -.5, z: 0, yaw: 0, pitch: 0, dist: 18 * k }, top: { x: 5, y: 0, z: .6, yaw: 0, pitch: 1.5, dist: 18 * k } }; };
const s = stage(device, format, { poses, hover() { if (!onCard && !s?.mouse) point(null); }, click() { keep(); }, focus() { const c = pin ?? spot; c ? s.rig.go({ x: time * LONG, y: c[1], z: c[0], dist: 4.5 }) : s.rig.go(poses(s).angle); } });

// ------------------------------------------------------------ choosing dots: a circle on the slice where the dots are now
const radius = () => +$('#size').value / 100, p = [];
function choose(c) {      // light every dot inside the circle, and remember the one nearest the middle
  if (!c || !f.known) { f.light(null); dot = -1; $('#pick').hidden = true; stale = true; return; } const r = radius() ** 2; let best = 1e9; dot = -1;
  const n = f.light((i) => { f.where(i, time, p); const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2; if (d < best && d < r) { best = d; dot = i; } return d < r; }); stale = true; $('#pick').hidden = !pin || dot < 0; held = n;
}
let held = 0; const point = (c) => { spot = c; if (!pin) choose(c); };
const keep = () => { if (pin) { pin = null; choose(spot); } else if (spot && (f.any || !f.known)) { pin = spot; $('#pick').hidden = dot < 0; } stale = true; tools(); };
const el = $('#card'), flat = (e) => { const r = el.getBoundingClientRect(); return [((e.clientX - r.left) / r.width * 2 - 1) * VIEW, (1 - (e.clientY - r.top) / r.height * 2) * VIEW]; };
el.addEventListener('pointermove', (e) => { onCard = true; point(flat(e)); }); el.addEventListener('pointerleave', () => { onCard = false; point(null); }); el.addEventListener('click', (e) => { point(flat(e)); keep(); });

// ------------------------------------------------------------ controls
const play = (on) => { playing = on; $('#play').textContent = on ? 'Pause' : 'Play'; }; $('#play').onclick = () => { if (!playing && time >= 1) time = 0; play(!playing); };
const again = (kind, steps) => { pin = null; choose(null); tools(); f.start(kind, steps); time = 0; play(true); };
const setKind = choice($('#src'), KINDS, (k) => again(k, f.steps)), setSteps = choice($('#steps'), [1, 2, 4, 8, 50].map((n) => [n, String(n)]), (n) => again(f.kind, n)); setKind(0); setSteps(50);
button('New noise', $('#run'), () => { f.shuffle(); again(f.kind, f.steps); }); const onlyEl = button('Only these', $('#run'), () => { f.only = !f.only; press(onlyEl, f.only); }), dropEl = button('Let go', $('#run'), () => { pin = null; choose(null); tools(); });
button('Fly there', $('#acts'), () => { if (dot < 0) return; f.where(dot, time, p); s.rig.go({ x: time * LONG, y: p[1], z: p[0], dist: 2.6 }); });
const tools = () => { dropEl.hidden = onlyEl.hidden = !pin; if (!pin) { f.only = false; press(onlyEl, false); } }; tools();
$('#when').oninput = (e) => { play(false); time = e.target.value / 1000; if (!pin) choose(spot); }; $('#threads').oninput = (e) => { f.threads = (e.target.value / 100) ** 2 * .65; }; $('#threads').oninput({ target: $('#threads') }); $('#size').oninput = () => choose(pin ?? spot);
addEventListener('keydown', (e) => { if (e.target.tagName === 'INPUT') return; if (e.key === 'Escape') dropEl.onclick(); if (e.key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); $('#play').onclick(); } });
s.tag('Noise', () => [0, -3.1, 0]); s.tag('Picture', () => [LONG, -3.1, 0]);

// ------------------------------------------------------------ the flat view and one dot's neurons
const S = 640, vc = $('#view').getContext('2d'), img = vc.createImageData(S, S), px = new Uint32Array(img.data.buffer), brain = $('#brain'), bc = brain.getContext('2d');
function flatView() {
  px.fill(0xff000000); const R = 1.9, hex = (a) => Math.max(0, Math.min(255, (a * .5 + .5) * 255)); for (let i = 0; i < N; i++) { if (f.only && f.any && !f.lit[i]) continue; f.where(i, time, p); const x = (p[0] / VIEW + 1) * S / 2, y = (1 - p[1] / VIEW) * S / 2; if (x < 3 || y < 3 || x > S - 4 || y > S - 4) continue; const k = f.any && !f.lit[i] ? .22 : 1, c = 0xff000000 | ((hex(p[4]) * k) << 16) | ((hex(p[3]) * k) << 8) | (hex(p[2]) * k); for (let v = Math.ceil(y - R); v <= y + R; v++) for (let u = Math.ceil(x - R); u <= x + R; u++) px[v * S + u] = c; } vc.putImageData(img, 0, 0);
  const c = pin ?? spot, ring = $('#ring'); ring.style.display = c && !(pin && time !== pin[2]) ? 'block' : 'none'; if (c) { const q = radius() / VIEW * 50; ring.style.left = `${(c[0] / VIEW + 1) * 50 - q}%`; ring.style.top = `${(1 - c[1] / VIEW) * 50 - q}%`; ring.style.width = ring.style.height = `${q * 2}%`; }
}
function inside() {      // the dot in the middle of the circle: its place and colour, its 5 x 384 neurons, and where it is told to go
  f.where(dot, time, p); const t = f.think(p, Math.min(time, 1 - 1 / f.steps), f.kind), w = brain.clientWidth, h = brain.clientHeight, r = Math.min(devicePixelRatio, 2); if (brain.width !== Math.round(w * r)) { brain.width = Math.round(w * r); brain.height = Math.round(h * r); } bc.setTransform(r, 0, 0, r, 0, 0); bc.clearRect(0, 0, w, h); const u = w / 480;
  const rgb = (a) => `rgb(${[a[2], a[3], a[4]].map((v) => Math.max(0, Math.min(255, (v * .5 + .5) * 255)) | 0)})`, mid = 125 * u, disc = (x, y, q) => { bc.beginPath(); bc.arc(x, y, q, 0, 7); bc.fill(); };
  t.act.forEach((a, l) => { const m = Math.max(...a, .1); for (let i = 0; i < WID; i++) { const v = Math.max(0, a[i]) / m, x = (66 + l * 72 + (i % 12) * 5) * u, y = (27 + ((i / 12) | 0) * 6.2) * u; bc.fillStyle = `rgba(245,196,81,${(.1 + .9 * v).toFixed(3)})`; disc(x, y, (1 + 1.5 * v) * u); } });
  bc.fillStyle = rgb(p); disc(26 * u, mid, 11 * u); const a = [450 * u, mid], q = Math.hypot(t.go[0], t.go[1]) || 1, d = [t.go[0] / q, -t.go[1] / q], e = (8 + 16 * Math.min(1, q / 3)) * u; bc.strokeStyle = '#f2f1ec'; bc.lineWidth = 2 * u; bc.beginPath(); bc.moveTo(a[0] - d[0] * e, a[1] - d[1] * e); bc.lineTo(a[0] + d[0] * e, a[1] + d[1] * e); for (const g of [2.5, -2.5]) { bc.moveTo(a[0] + d[0] * e, a[1] + d[1] * e); bc.lineTo(a[0] + d[0] * e + (d[0] * Math.cos(g) - d[1] * Math.sin(g)) * 8 * u, a[1] + d[1] * e + (d[0] * Math.sin(g) + d[1] * Math.cos(g)) * 8 * u); } bc.stroke();
  bc.fillStyle = 'rgba(242,241,236,.78)'; bc.font = `${12 * u}px Inter, sans-serif`; bc.textAlign = 'center'; for (const [x, y] of [[26, 'Dot'], [239, '1 920 neurons, five layers'], [450, 'Go']]) bc.fillText(y, x * u, 12 * u); $('#pick b').textContent = 'What one dot is told'; $('#pick p').textContent = 'The dot in the middle of your circle: the network reads its place, its colour and the time, and answers with a direction.';
}

// ------------------------------------------------------------ loop
let due = 1, reading = false, seen = -1, shown = -1; f.start(0, 50); play(true);
if (new URLSearchParams(location.search).has('test')) { window.worst = await f.test(); console.log('largest difference from PyTorch', window.worst); f.start(); }
document.body.classList.remove('loading');
s.run((dt, pass, m, proj) => {
  due = Math.min(1, due + dt * 14); if (due >= 1 && f.advance()) due = 0; if (f.done === f.steps && f.known !== f.steps && !reading) { reading = true; f.read().finally(() => { reading = false; stale = true; choose(pin ?? spot); }); }
  if (playing) { time = Math.min(1, time + dt / 7); if (time >= 1) play(false); if (!pin && spot) choose(spot); }
  if (s.mouse && !s.rig.busy()) { const c = s.meet(...s.mouse, time * LONG), ok = c && Math.abs(c[0]) < 3.2 && Math.abs(c[1]) < 3.2; if (ok || !onCard) { const key = ok ? c[0] * 1e3 + c[1] + time : -1; if (key !== seen) { seen = key; point(ok ? c : null); } } s.canvas.classList.toggle('hit', f.any); }
  if (pin && pin[2] === undefined) pin[2] = time;
  if (f.known && (shown !== time || stale)) { shown = time; stale = false; flatView(); if (pin && dot >= 0) inside(); $('#when').value = time * 1000; $('#stage').textContent = `${Math.round(time * 100)} %`; $('#what').textContent = f.any ? `${count(held)} dots in the circle` : time < .02 ? 'Noise' : `Step ${Math.min(f.steps, Math.ceil(time * f.steps))} of ${f.steps}`; }
  const ps = pass(); f.draw(ps, m, proj, s.canvas.width, s.canvas.height, time, .021); ps.end();
}, () => playing || f.done < f.steps || reading);
