// I-JEPA: one part looks at the photo, one guesses what the hidden patches would look like to the first.
import { $, press, choice, stop, nav, card } from './stage.js?v=30';
import { wake, still } from './rest.js?v=1';
import { createIJepa, N as ALL, GRID, SIDE, WIDE } from './ijepa.js?v=5';
import { createNetwork } from './network.js?v=34';
import { createNets } from './nets.js?v=43';
import { createPhoto, flat, clamp, SHOW, HINT, START, image } from './photo.js?v=19';
import { createTabs, keys } from './tabs.js?v=27';
import { live, offer, expose } from './saved.js?v=17';
import { savedIJepa } from './savedmodels.js?v=21';
if (!live) $('#msg').textContent = 'Loading'; nav(); const device = await card((a) => { if (!live) return {}; if (!a.features.has('shader-f16')) stop('This graphics card cannot run the model here.'); return { requiredFeatures: ['shader-f16'] }; }), format = navigator.gpu.getPreferredCanvasFormat();
let V, nets; try { V = !live ? await savedIJepa(device) : await createIJepa(device, undefined, (v) => $('#bar').style.setProperty('--p', `${v * 100}%`)); nets = []; for (const k of ['eyes', 'guess']) nets.push(await createNetwork(device, format, null, k, 'assets/ijepa/', V[k])); } catch (e) { console.error(e); stop('The model could not be loaded.'); }
const [eyes, guess] = nets;

// ------------------------------------------------------------ what is hidden
const shape = { none: () => 0, middle: (r, c) => r >= 5 && r < 11 && c >= 5 && c < 11, side: (r, c) => c >= 8, blocks: (r, c) => (r >= 1 && r < 7 && c >= 1 && c < 8) || (r >= 8 && r < 14 && c >= 3 && c < 10) || (r >= 4 && r < 11 && c >= 10 && c < 16) }, drawn = new Uint8Array(ALL), hiddenNow = () => Uint8Array.from({ length: ALL }, (_, t) => +(drawn[t] || shape[mode](t >> 4, t & 15)));
let mode = 'none', hidden = new Uint8Array(ALL), P, stamp = 0, gStamp = 0, F = null, guessed = null, near = null, wait = 0; const anyHidden = () => hidden.includes(1), eye = flat(SIDE, { willReadFrequently: true }), big = flat(SHOW), DARK = '#0d0f12', e = SHOW / GRID;
// the brush: every patch whose middle it passes. One patch always stays, or there is nothing to guess from
function cover(a, b) { if (!a) { drawn.fill(0); return; } const x = b[0] - a[0], y = b[1] - a[1], q = x * x + y * y || 1; for (let t = 0; t < ALL; t++) { const u = ((t & 15) + .5) / GRID, v = ((t >> 4) + .5) / GRID, k = clamp(((u - a[0]) * x + (v - a[1]) * y) / q); if (Math.hypot(u - a[0] - k * x, v - a[1] - k * y) < .085) { drawn[t] = 1; if (hiddenNow().every((h) => h)) drawn[t] = 0; } } }
const dark = (g) => { g.fillStyle = DARK; hidden.forEach((h, t) => { if (h) g.fillRect((t & 15) * e, (t >> 4) * e, e, e); }); };
// the guess, painted with the visible patches most like it, and a line around it
const under = (g) => { if (!anyHidden()) return; dark(g); if (near) { hidden.forEach((h, t) => { if (h) near[t].forEach((j, k) => { g.globalAlpha = 1 / (k + 1); g.drawImage(P.big.canvas, (j & 15) * e, (j >> 4) * e, e, e, (t & 15) * e, (t >> 4) * e, e, e); }); }); g.globalAlpha = 1; } };
const over = (g) => { if (!anyHidden()) return; const at = (r, c) => r >= 0 && c >= 0 && r < GRID && c < GRID && hidden[r * GRID + c]; g.strokeStyle = '#f2f1ec'; g.lineWidth = 3; g.setLineDash([14, 10]); g.beginPath(); for (let r = 0; r <= GRID; r++) for (let c = 0; c <= GRID; c++) { if (!!at(r, c) !== !!at(r - 1, c)) { g.moveTo(c * e, r * e); g.lineTo((c + 1) * e, r * e); } if (!!at(r, c) !== !!at(r, c - 1)) { g.moveTo(c * e, r * e); g.lineTo(c * e, (r + 1) * e); } } g.stroke(); g.setLineDash([]); };

// ------------------------------------------------------------ the scene and the photo
const paint = () => P?.source && P.paint(), say = () => { $('#hint').textContent = N.hint() ?? P.hint() ?? (P.patch >= 0 && hidden[P.patch] ? (near ? 'Bright: the visible patches most like its guess here. Blue: where the guesser looks to fill it in.' : 'Guessing what is here.') : P.patch >= 0 ? 'Bright: what I-JEPA thinks belongs with this patch.' : P.live ? HINT : anyHidden() ? (near ? 'It never saw the part inside the line. Its guess is painted with the visible patches most like it.' : 'Guessing what was hidden.') : HINT); };
const N = createNets(device, format, nets, { blind: (n) => n === eyes && !!hidden[P.patch], info: [['Eyes', 'look at what is visible'], ['Guesser', 'fills in what is hidden']], sees: nets, shown: (n) => n !== guess || anyHidden(), far: [0, 27, 32], view: { x: 9.67, y: 0.33, z: -0.2, yaw: 0.62, pitch: 0.14, dist: 0.804 }, paint, say: () => P && say(), onPatch: (i) => P.point(i), onKeep: () => P.keep(P.patch), parts: ['where each of a block’s 16 heads looks', '5 120 per block, 1 536 in the guesser'] }), { s } = N;
const shot = () => `${P.source === 'groceries' ? 'g' + P.tile : P.source}_${mode}`, lost = (e) => { console.error(e); $('#hint').textContent = 'That did not load. Try again.'; };
P = createPhoto({ fixed: !live, grid: GRID, camera: 'snap', cover, under, over, say, onSource() { tabs.moved(); }, onPatch(i) { for (const n of nets) { n.patch = i; n.peek = i >= 0 && i !== P.kept; n.send(); } }, veil: () => N.veil(P.patch, like(P.patch)), onShoot: shoot });
// the eyes go first; the guesser begins when they are done
function shoot(soon) { const was = anyHidden(); hidden = hiddenNow(); setHide(mode === 'none' && drawn.includes(1) ? 'drawn' : mode); F = guessed = near = null; alikeOf = -1; guess.stop(); gStamp = 0; const b = N.netEls[1], any = anyHidden(); b.disabled = !any; press(b, guess.on && any); b.style.opacity = any ? '' : .4; if (!any && guess.pin) N.pin(guess, null); if (any !== was) s.home(); paint(); say(); clearTimeout(wait);
  if (!live) { eyes.E.get(shot()).then((ok) => { if (ok) { stamp++; wake(); } }).catch(lost); return; }
  wait = setTimeout(() => { eye.drawImage(P.big.canvas, 0, 0, SIDE, SIDE); eyes.E.input(eye.getImageData(0, 0, SIDE, SIDE).data, hidden); stamp++; wake(); }, soon ? 300 : 0); }
const setHide = choice($('#hide'), [['none', 'Nothing'], ['middle', 'The middle'], ['side', 'The right half'], ['blocks', 'Three blocks']], (k) => { mode = k; P.uncover(); P.shoot(); }); setHide(mode);

// every patch as numbers of the same size, less what the visible patches share
let shared = null, alikeOf = -1, alike = null; const unit = (f, at) => { for (const t of at) { let q = 1e-12; const o = t * WIDE; for (let k = 0; k < WIDE; k++) { f[o + k] -= shared[k]; q += f[o + k] ** 2; } q = 1 / Math.sqrt(q); for (let k = 0; k < WIDE; k++) f[o + k] *= q; } }, dot = (a, i, b, j) => { let q = 0; i *= WIDE; j *= WIDE; for (let k = 0; k < WIDE; k++) q += a[i + k] * b[j + k]; return q; }, cells = (h) => [...hidden.keys()].filter((t) => hidden[t] === h);
function like(p) { const f = p < 0 ? null : hidden[p] ? guessed : F; if (!f) return null; if (alikeOf !== p) { alikeOf = p; alike = Float32Array.from({ length: ALL }, (_, j) => (j === p ? 1 : hidden[j] ? 0 : clamp((dot(f, p, F, j) - .15) / .6))); } return alike; }
async function settled(n) { const key = stamp;
  if (!live) { if (n === eyes) { F = eyes.E.rows(); if (anyHidden() && await guess.E.get(shot()).catch(lost) && key === stamp) gStamp = key; } else { guessed = guess.E.rows(); near = guess.E.near(hidden); } alikeOf = -1; paint(); say(); wake(); return; }
  if (n === eyes) { const f = new Float32Array(await eyes.E.read(V.seen)); if (key !== stamp) return; const vis = cells(0); shared = new Float32Array(WIDE); for (const t of vis) { const o = t * WIDE; let a = 0, b = 0; for (let k = 0; k < WIDE; k++) { a += f[o + k]; b += f[o + k] ** 2; } a /= WIDE; const z = 1 / Math.sqrt(b / WIDE - a * a + 1e-9); for (let k = 0; k < WIDE; k++) { f[o + k] = (f[o + k] - a) * z; shared[k] += f[o + k] / vis.length; } } unit(f, vis); F = f; if (anyHidden()) gStamp = key; }
  else { const f = new Float32Array(await guess.E.read(V.said)); if (key !== stamp || !F) return; const vis = cells(0), hid = cells(1); unit(f, hid); guessed = f; near = []; for (const t of hid) near[t] = vis.map((j) => [dot(f, t, F, j), j]).sort((a, b) => b[0] - a[0]).slice(0, 4).map(([, j]) => j); }
  alikeOf = -1; paint(); say(); wake(); }
const tabs = createTabs(s, device, format, { name: 'I-JEPA', dir: (k) => `group/ijepa/${k}`, shelf: () => 'ijepa', photo: () => P.source, pick: (k) => P.use(k),
  about: { network: 'I-JEPA learned from pictures alone, by hiding parts and guessing what they mean, not how they look. The photo goes in on the left and passes through 32 blocks. ' + (live ? 'It runs live on your GPU.' : 'This is a saved run of the real model.'), groups: 'Each dot is one patch of the photo. Patches I-JEPA sees as alike sit together and share a colour.', shelf: '64 products, placed by what I-JEPA finds alike after its last block. Its last blocks are shaped for guessing, not for telling things apart, so it does better before them.' } });
keys(tabs, s, { arrow: N.arrow, escape() { N.picked() ? N.pin(null) : P.kept >= 0 ? P.drop() : N.escape(); } });

const first = tabs.first.photo ?? 'moon'; if (!live) { offer('670 MB', 'Downloads the model, so you can use your own photos and hide any part'); const pic_ = START[first] && image(first).catch(() => {}); await V.early(`${first === 'groceries' ? 'g45' : first}_none`, (v) => $('#bar').style.setProperty('--p', `${v * 100}%`)).catch(lost); await pic_; } document.body.classList.remove('loading'); await P.use(first); tabs.to(tabs.first.view); let working = true;
s.run((dt, pass, m, proj, enc) => { if (P.live) P.draw(); for (const n of nets) n.pace = still() > 1 ? 3 : 2; working = N.step(dt, enc, (n) => { const key = n === eyes ? stamp : gStamp; return key && { key, done: () => settled(n), feed(E, tex) { big.drawImage(P.big.canvas, 0, 0); dark(big); device.queue.copyExternalImageToTexture({ source: big.canvas }, { texture: tex }, [SHOW, SHOW]); } }; });
  const p = pass(); if (tabs.view === 'network') N.draw(p, m, proj, dt); p.end(); }, () => working || P.live);
expose({ kind: 'ijepa', nets, modes: Object.keys(shape), use: (k, i) => P.use(k, i), hide: (k) => { mode = k; P.uncover(); P.shoot(); }, clear: () => { F = guessed = near = null; }, seen: () => (F && (!anyHidden() || near) ? { F, guessed, near } : null) });
