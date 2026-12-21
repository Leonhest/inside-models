// The network view. Every dot is one attention value or one neuron, read straight from the running model on the GPU.
import { createEngine, KINDS, O } from './engine.js?v=9';
import { createLinks, USUAL } from './links.js?v=2';
export const HI = 3, WI = 4, GAP = 0.62;
export const xA = (l) => 2.1 + l * 1.5, xN = (l) => xA(l) + GAP, XEND = xN(11) + 1.7;
const SHOW = 1024;

// given: an engine that is already running, with its own sizes (K) and one store per block (acts, probs). Those models are large, so each input goes through once and stays readable.
export async function createNetwork(device, format, progress, kind = 'dino', base = 'assets/live/', given = null) {
  const { T, PRE, P: PATCHES, G, HEADS = 12, M = 3072, BLOCKS = 12, W = 768, mean = !given && kind !== 'words', abs = false, time = 0, HV = 0 } = given?.K ?? KINDS[kind], FIRST = time ? `(u32(c.last) * ${PATCHES}u)` : `${PRE}u`, COLS = { 1536: 46, 3072: 64, 4096: 74, 5120: 80, 6144: 90 }[M], ROWS = Math.ceil(M / COLS), np = WI / COLS, thin = np * 16, stepX = 18 / BLOCKS, gap = GAP * stepX / 1.5, xA = (l) => 2.1 + l * stepX, xN = (l) => xA(l) + gap, XEND = xN(BLOCKS - 1) + 1.7, SHEETS = BLOCKS * 2, seen = (s) => abs ? `abs(${s})` : s;
  const A = HEADS * PATCHES, B = A + M, DOTS = BLOCKS * B, pitch = G + 1.5, ap = WI / (4 * pitch - 1) * (HEADS > 12 ? .75 : 1), ENDS = PATCHES * 4;
  const bin = async (f) => { const r = await fetch((f === 'slot.bin' && given?.slot) || base + (given ? kind + '_' : '') + f); if (!r.ok) throw new Error(f); return r.arrayBuffer(); };
  const saved = !!given?.saved, [slot, range, pca] = [new Uint32Array(await bin('slot.bin')), ...(saved ? [new Float32Array(4), new Float32Array(4)] : [new Float32Array(await bin('range.bin')), new Float32Array(await bin('pca.bin'))])];      // saved: the levels are ready, see js/saved.js
  if (given) for (let i = 0; i < range.length; i += 2) { range[i] += range[i + 1] * .5; range[i + 1] *= .85; }       // these sheets are denser, so only neurons well above their usual light up
  const E = given ?? await createEngine(device, base, progress, kind), U = GPUBufferUsage;
  const mk = (data, usage = U.STORAGE) => { const b = device.createBuffer({ size: data.byteLength, usage: usage | U.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };

  // place of every dot: x runs through the blocks; w = its sheet (two per block: attention, neurons)
  const pos = new Float32Array(DOTS * 4);
  for (let l = 0; l < BLOCKS; l++) {
    for (let h = 0; h < HEADS; h++) for (let p = 0; p < PATCHES; p++) { const u = (h % 4) * pitch + (p % G), v = ((h / 4) | 0) * pitch + ((p / G) | 0); pos.set([xA(l), (pitch * HEADS / 8 - 1 - v) * ap, (u - (pitch * 2 - 1.25)) * ap, l * 2], (l * B + h * PATCHES + p) * 4); }
    for (let i = 0; i < M; i++) { const s = slot[l * M + i]; pos.set([xN(l), ((ROWS - 1) / 2 - ((s / COLS) | 0)) * np, ((s % COLS) - (COLS - 1) / 2) * np, l * 2 + 1], (l * B + A + i) * 4); }
  }
  const posBuf = mk(pos), rangeBuf = mk(range), pcaBuf = mk(pca), target = E.buf((DOTS + ENDS) * 4), level = E.buf((DOTS + ENDS) * 4), whole = E.buf((DOTS + ENDS) * 4), offs = E.buf(DOTS * 4), conn = E.buf(DOTS * 4), lineBuf = E.buf(64 * 32);
  const ctl = new Int32Array([-1, -1, 0, 0]), ctlBuf = mk(ctl, U.UNIFORM), probe = E.buf(PATCHES * 4), pickBuf = E.buf(16), zero = new Uint32Array(4), easeU = mk(new Float32Array(4), U.UNIFORM), ek = new Float32Array(4);
  const uni = new Float32Array(28 + SHEETS * 4), uniBuf = mk(uni, U.UNIFORM), sheets = Array.from({ length: SHEETS }, () => [0, 0, 0, 1]), ends = [1, 1];

  const compute = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }) } });
  const READ = `enable f16; struct C { sel: i32, mode: i32, at: i32, last: i32 }; struct L { l: u32 };
@group(0) @binding(0) var<uniform> c: C; @group(0) @binding(1) var<uniform> q: L;`;
  // where a head looks from the chosen patch; with none chosen, the average over all patches, or for words the last token
  // a clip: queries and keys are kept, so any single look is worked out when asked for. With no patch chosen, the mean over the patches of this moment
  const bindTime = (n) => time ? `@group(0) @binding(${n}) var<storage, read> zz: array<vec2<f32>>; @group(0) @binding(${n + 1}) var<storage, read> see: array<u32>;` : '', PR = time ? 'array<vec4<f16>>' : 'array<f32>';
  const GAZE = time ? `fn look(h: u32, t: u32, j: u32) -> f32 { var d = 0.; let a = t * ${HEADS * HV * 2} + h * ${HV}; let b = j * ${HEADS * HV * 2} + ${HEADS * HV} + h * ${HV}; for (var i = 0u; i < ${HV}; i++) { d += dot(vec4<f32>(pr[a + i]), vec4<f32>(pr[b + i])); } let z = zz[h * ${T} + t]; return exp(d * ${1 / Math.sqrt(HV * 4)} - z.x) / z.y; }
fn gaze(h: u32, to: u32) -> f32 { let j = ${FIRST} + to; if (see[j] == 0) { return 0.; } if (c.sel >= 0) { return select(0., look(h, u32(c.sel), j) * ${Math.max(1, T / PATCHES / 2)}., see[u32(c.sel)] == 1); } var s = 0.; var n = 1e-9; for (var q = 0u; q < ${PATCHES}; q++) { let t = ${FIRST} + q; if (see[t] == 1) { s += look(h, t, j); n += 1.; } } return s / n; }
` : `fn gaze(h: u32, to: u32) -> f32 { if (c.sel >= 0) { return pr[(h * ${T} + u32(c.sel) + ${PRE}) * ${T} + ${PRE} + to]; } ${mean ? `var s = 0.; for (var t = ${PRE}u; t < ${T}; t++) { s += pr[(h * ${T} + t) * ${T} + ${PRE} + to]; } return s / ${T - PRE}.;` : `return pr[(h * ${T} + ${given ? 'u32(c.last)' : T - 1}) * ${T} + ${PRE} + to];`} }
`;
  // a saved run: one byte per level, 63 = 1.6. For each neuron, or head and place, one after the other: every patch, then the one for no patch chosen (in a clip, one for every moment). See js/saved.js
  const MO = time ? T / PATCHES : 1, ROW = PATCHES * MO + MO, byte = (n, i) => `f32((${n}[(${i}) / 4] >> (8 * ((${i}) % 4))) & 255) * ${1.6 / 63}`, bytes_ = (n, at) => `@group(0) @binding(${at}) var<storage, read> ${n}: array<u32>;\n`, CTL = `struct C { sel: i32, mode: i32, at: i32, last: i32 }; struct L { l: u32 }; @group(0) @binding(0) var<uniform> c: C;\n`, KEPT = '@group(0) @binding(1) var<uniform> q: L; @group(0) @binding(3) var<storage, read_write> o: array<f32>;\n';
  const CELL = (at) => bytes_('a', at) + `fn a_(i: u32, t: u32) -> f32 { let k = i * ${ROW} + t; return ${byte('a', 'k')}; }\nfn row() -> u32 { if (c.sel < 0) { return ${PATCHES * MO}u${MO > 1 ? ' + u32(c.last)' : ''}; } return u32(c.sel); }\n`;
  // a patch of a clip looks around in its own moment; in the others, or while its looks are still on their way, the average is shown
  const LOOKS = (at, more) => bytes_('pr', at) + (MO > 1 ? bytes_('de', more) + `fn pr_(i: u32) -> f32 { let m = u32(c.last); if (c.sel >= 0 && u32(c.sel) / ${PATCHES} == m && de[0] == m + 1) { let k = 4 + i * ${PATCHES} + u32(c.sel) % ${PATCHES}; return ${byte('de', 'k')}; } let k = i * ${MO} + m; return ${byte('pr', 'k')}; }\n` : `fn pr_(i: u32) -> f32 { let k = i * ${ROW} + select(u32(c.sel), ${PATCHES}u, c.sel < 0); return ${byte('pr', 'k')}; }\n`);
  const readHeads = compute(saved ? CTL + LOOKS(2, 4) + KEPT + `@compute @workgroup_size(${PATCHES}) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let k = g.y * ${PATCHES} + g.x; o[q.l * ${B} + k] = pr_(k); }` : READ + GAZE + `
@group(0) @binding(2) var<storage, read> pr: ${PR}; @group(0) @binding(3) var<storage, read_write> o: array<f32>; ${bindTime(4)}
@compute @workgroup_size(${PATCHES}) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let v = gaze(g.y, g.x) * ${PATCHES}.;              // 1 = an even share of attention
  o[q.l * ${B} + g.y * ${PATCHES} + g.x] = clamp((v - .6) / 5., 0., 1.6); }`);
  const readNeurons = compute(saved ? CTL + CELL(2) + KEPT + `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { for (var k = 0u; k < 4; k++) { let i = g.x * 4 + k; o[q.l * ${B} + ${A} + i] = a_(i, row()); } }` : READ + `
@group(0) @binding(2) var<storage, read> a: array<vec4<f16>>; @group(0) @binding(3) var<storage, read_write> o: array<f32>; @group(0) @binding(4) var<storage, read> r: array<vec4<f32>>; ${time ? '@group(0) @binding(5) var<storage, read> see: array<u32>;' : ''}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var s = vec4<f32>(); ${time ? 'var seen = 0.; if (c.sel >= 0) { seen = f32(see[u32(c.sel)]); }' : ''} if (c.sel < 0) { ${time ? `for (var t = ${FIRST}; t < ${FIRST} + ${PATCHES}; t++) { s += vec4<f32>(a[t * ${M / 4} + g.x]); seen += f32(see[t]); } s /= max(seen, 1.);` : given && !mean ? `s = vec4<f32>(a[u32(c.last) * ${M / 4} + g.x]);` : kind === 'words' ? `s = vec4<f32>(a[${(T - 1) * M / 4} + g.x]);` : `for (var t = ${PRE}u; t < ${T}; t++) { s += vec4<f32>(a[t * ${M / 4} + g.x]); } s /= ${PATCHES}.;`} } else { s = vec4<f32>(a[u32(c.sel + ${PRE}) * ${M / 4} + g.x]); }
  for (var k = 0u; k < 4; k++) { let i = g.x * 4 + k; let w = r[q.l * ${M} + i]; let lh = select(w.zw, w.xy, c.sel < 0); o[q.l * ${B} + ${A} + i] = ${time ? 'select(0., 1., seen > 0.) * ' : ''}clamp((${seen('s[k]')} - lh.x) / lh.y, 0., 1.6); } }`);
  const readProbe = compute(saved ? CTL + CELL(2) + LOOKS(3, 6) + `@group(0) @binding(5) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(${PATCHES}) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let i = u32(c.at); if (c.mode == 1) { o[g.x] = min(1., a_(i, g.x${MO > 1 ? ` + u32(c.last) * ${PATCHES}` : ''})); } else { o[g.x] = min(1., pr_(i * ${PATCHES} + g.x)); } }` : READ + GAZE + `
@group(0) @binding(2) var<storage, read> a: array<vec4<f16>>; @group(0) @binding(3) var<storage, read> pr: ${PR}; @group(0) @binding(4) var<storage, read> r: array<vec4<f32>>; @group(0) @binding(5) var<storage, read_write> o: array<f32>; ${bindTime(6)}
@compute @workgroup_size(${PATCHES}) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let i = u32(c.at);
  if (c.mode == 1) { let w = r[q.l * ${M} + i]; o[g.x] = ${time ? `f32(see[g.x + ${FIRST}]) * ` : ''}clamp((${seen(`f32(a[(g.x + ${FIRST}) * ${M / 4} + i / 4][i % 4])`)} - w.z) / w.w, 0., 1.); }
  else { o[g.x] = clamp((gaze(i, g.x) * ${PATCHES}. - .6) / 5., 0., 1.); } }`);
  const readOut = compute(saved ? `${MO > 1 ? 'struct C { sel: i32, mode: i32, at: i32, last: i32 }; @group(0) @binding(3) var<uniform> c: C; ' : ''}@group(0) @binding(0) var<storage, read> f: array<f32>; @group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(${PATCHES}) fn main(@builtin(global_invocation_id) g: vec3<u32>) { for (var k = 0u; k < 3; k++) { o[${DOTS} + g.x * 4 + k] = f[(${MO > 1 ? `u32(c.last) * ${PATCHES} + ` : ''}g.x) * 3 + k]; } }` : `enable f16;
@group(0) @binding(0) var<storage, read> f: array<vec4<f16>>; @group(0) @binding(1) var<storage, read> w: array<vec4<f32>>; @group(0) @binding(2) var<storage, read_write> o: array<f32>; ${time ? 'struct C { sel: i32, mode: i32, at: i32, last: i32 }; @group(0) @binding(3) var<uniform> c: C; @group(0) @binding(4) var<storage, read> see: array<u32>;' : ''}
@compute @workgroup_size(${PATCHES}) fn main(@builtin(global_invocation_id) g: vec3<u32>) { var s = vec3<f32>(); ${time ? `if (see[g.x + ${FIRST}] == 0) { for (var k = 0u; k < 3; k++) { o[${DOTS} + g.x * 4 + k] = .03; } return; }` : ''}
  for (var i = 0u; i < ${W / 4}; i++) { let v = vec4<f32>(f[(g.x + ${FIRST}) * ${W / 4} + i]) - w[i]; s += vec3(dot(v, w[${W / 4} + i]), dot(v, w[${W / 2} + i]), dot(v, w[${W * 3 / 4} + i])); }
  for (var k = 0u; k < 3; k++) { o[${DOTS} + g.x * 4 + k] = clamp(.5 + s[k] * .25, .04, 1.); } }`);
  const ease = compute(`struct K { up: f32, down: f32 }; @group(0) @binding(0) var<uniform> k: K; @group(0) @binding(1) var<storage, read> a: array<f32>; @group(0) @binding(2) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < arrayLength(&a)) { let d = a[g.x] - b[g.x]; b[g.x] += d * select(k.down, k.up, d > 0.); } }`);
  const VIEW = `struct V { m: mat4x4<f32>, scale: vec2<f32>, px: vec2<f32>, mouse: vec2<f32>, pick: f32, isoA: f32, isoB: f32, conn: f32, ends: vec2<f32>, sh: array<vec4<f32>, ${SHEETS}> }; @group(0) @binding(0) var<uniform> v: V;\n`;
  // the brightest visible dot close to the pointer
  const pickPipe = compute(VIEW + `@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>; @group(0) @binding(2) var<storage, read> lv: array<f32>; @group(0) @binding(3) var<storage, read_write> best: atomic<u32>; @group(0) @binding(4) var<storage, read> cl: array<f32>; @group(0) @binding(5) var<storage, read> wh: array<f32>; @group(0) @binding(6) var<storage, read> off: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x >= ${DOTS}u) { return; } let w = pos[g.x]; let s4 = v.sh[u32(w.w)]; if (s4.w < .3) { return; }
  let c = v.m * vec4(w.xyz + s4.xyz, 1.); let d = length((c.xy / c.w - v.mouse) / v.px); if (c.w < .05) { return; }
  if (d < 18.) { var l = select(lv[g.x], cl[g.x], v.conn > .5); if (v.conn < -.5) { l = abs(lv[g.x] - wh[g.x]) * 2.; } if (off[g.x] > .5) { l = 1.3; } let s = (.12 + clamp(l, 0., 1.3)) * (1. - d / 18.); atomicMax(&best, (u32(s * 5600.) << 19u) | g.x); } }`);
  // how hard one neuron pushes another, from the weights alone: out-weights of one times in-weights of the other
  const wires = saved ? null : compute(given ? `struct K { i: u32, m: u32, fwd: u32, pad: u32 }; @group(0) @binding(0) var<uniform> k: K; @group(0) @binding(1) var<storage, read> a: array<vec4<u32>>; @group(0) @binding(2) var<storage, read> b: array<vec4<u32>>; @group(0) @binding(3) var<storage, read_write> o: array<f32>;
${E.wires}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let from_ = select(g.x, k.i, k.fwd == 1); let to = select(k.i, g.x, k.fwd == 1); var s = 0.; var x = 0.; var y = 0.; var n = 0.;
  for (var d = 0u; d < ${E.wide}; d++) { let v = in_(to, d); let c = out_(d, from_); s += v * c; x += v; y += c; n += v * v; } ${E.even ? `s -= x * y / ${E.wide}.;` : ''} o[k.m * ${M} + g.x] = s / sqrt(n + 1e-12); }` : `enable f16; struct K { i: u32, m: u32, fwd: u32, pad: u32 }; @group(0) @binding(0) var<uniform> k: K;
@group(0) @binding(1) var<storage, read> a: array<vec4<f16>>; @group(0) @binding(2) var<storage, read> b: array<vec4<f16>>; @group(0) @binding(3) var<storage, read_write> o: array<f32>;
// a = the earlier block (writes), b = the later block (reads)
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let from_ = select(g.x, k.i, k.fwd == 1); let to = select(k.i, g.x, k.fwd == 1); var s = 0.; var n = 0.;
  for (var e = 0u; e < ${W}; e++) { let d = e * ${M} + from_; let u = f32(b[${O.uw} + (to * ${W} + e) / 4][e % 4]) * f32(b[${O.n2w} + e / 4][e % 4]);
    s += u * f32(a[${O.dw} + d / 4][d % 4]) * f32(a[${O.s2} + e / 4][e % 4]); n += u * u; }
  o[k.m * ${M} + g.x] = s / sqrt(n + 1e-9); }`);
  const wireOut = E.buf(BLOCKS * M * 4), links_ = !given && kind === 'dino' ? createLinks(E) : null; let usual = USUAL;
  const gEase = E.bind(ease, { 0: easeU, 1: target, 2: level }), gOut = E.bind(readOut, { 0: E.fin, ...(!saved && { 1: pcaBuf }), 2: target, ...(saved ? (MO > 1 && { 3: ctlBuf }) : time ? { 3: ctlBuf, 4: E.see } : {}) }), gPick = E.bind(pickPipe, { 0: uniBuf, 1: posBuf, 2: level, 3: pickBuf, 4: conn, 5: whole, 6: offs });
  const per = Array.from({ length: BLOCKS }, (_, l) => { const q = mk(new Uint32Array([l, 0, 0, 0]), U.UNIFORM); return {
    h: E.bind(readHeads, { 0: ctlBuf, 1: q, 2: E.qk?.[l] ?? E.probs?.[l] ?? E.prob, 3: target, ...(saved ? (MO > 1 && { 4: E.detail[l] }) : time ? { 4: E.z[l], 5: E.see } : {}) }), n: E.bind(readNeurons, { 0: ctlBuf, 1: q, 2: E.acts?.[l] ?? E.act, 3: target, ...(!saved && { 4: rangeBuf }), ...(time && !saved ? { 5: E.see } : {}) }), p: E.bind(readProbe, { 0: ctlBuf, ...(!saved && { 1: q }), 2: E.acts?.[l] ?? E.act, 3: E.qk?.[l] ?? E.probs?.[l] ?? E.prob, ...(!saved && { 4: rangeBuf }), 5: probe, ...(saved ? (MO > 1 && { 6: E.detail[l] }) : time ? { 6: E.z[l], 7: E.see } : {}) }) }; });

  const QUAD = `const Q = array<vec2<f32>, 6>(vec2(-1., -1.), vec2(1., -1.), vec2(-1., 1.), vec2(-1., 1.), vec2(1., -1.), vec2(1., 1.));\n`;
  const draw = (code, dst, depthWriteEnabled) => { const module = device.createShaderModule({ code }), b = { srcFactor: 'one', dstFactor: dst }; return device.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format, blend: { color: b, alpha: b } }] }, primitive: { topology: 'triangle-list' }, depthStencil: { format: 'depth24plus', depthWriteEnabled, depthCompare: 'less-equal' }, multisample: { count: 4 } }); };
  const dots = draw(VIEW + QUAD + `
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>; @group(0) @binding(2) var<storage, read> lv: array<f32>; @group(0) @binding(3) var<storage, read> cl: array<f32>; @group(0) @binding(4) var<storage, read> wh: array<f32>; @group(0) @binding(5) var<storage, read> off: array<f32>;
struct O { @builtin(position) p: vec4<f32>, @location(0) q: vec2<f32>, @location(1) @interpolate(flat) c: vec3<f32>, @location(2) @interpolate(flat) s: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> O { var o: O; let w = pos[n]; let sh = v.sh[u32(w.w)]; let neu = (u32(w.w) & 1u) == 1u; var k = sh.w; var l = lv[n]; let more = lv[n] - wh[n]; if (v.conn < -.5) { l = clamp(abs(more) * 2. - .04, 0., 1.4); } let gone = off[n] > .5; if (gone) { l = .3; }
  if (v.conn > .5) { l = cl[n]; } else if (v.isoA >= 0. && (f32(n) < v.isoA || f32(n) >= v.isoB)) { k *= .3; l = min(l, .2); }
  o.p = v.m * vec4(w.xyz + sh.xyz, 1.); k *= smoothstep(.2, 1.2, o.p.w);
  if (k < .02) { o.p = vec4(2., 2., 2., 1.); return o; } let e = pow(l, 1.25); let r = (.011 + .017 * min(e, 1.2)) * ${thin.toFixed(3)}; let halo = 1. + 2.4 * smoothstep(.45, 1.1, l);
  let least = .55 * v.px * o.p.w; let half_ = max(r * v.scale, least); var grow = 1.; if (f32(n) == v.pick) { grow = 2.3; }
  o.p += vec4(Q[i] * half_ * halo * grow, 0., 0.); o.q = Q[i] * halo; let shrink = min(1., r * v.scale.y / least.y); o.s = vec2(halo, half_.y * grow / o.p.w / v.px.y);
  let cold = select(vec3(.10, .22, .52), vec3(.42, .19, .05), neu); let warm = select(vec3(.30, .62, 1.), vec3(1., .56, .13), neu); let hot = select(vec3(.80, .93, 1.), vec3(1., .90, .66), neu);
  o.c = mix(mix(cold * .62, warm, clamp(e * 1.15, 0., 1.)), hot, smoothstep(.7, 1.4, l)) * (.35 + .65 * shrink) * k; if (v.conn < -.5) { o.c = mix(vec3(.05, .055, .065), select(vec3(1., .30, .20), vec3(.93, .96, 1.), more > 0.), clamp(e * 1.5, 0., 1.)) * (.35 + .65 * shrink) * k; } if (gone && v.conn < .5) { o.c = vec3(.42, .09, .06) * (.35 + .65 * shrink) * k; } if (f32(n) == v.pick) { o.c = vec3(1.); } return o; }
@fragment fn fs(o: O) -> @location(0) vec4<f32> { let d = length(o.q); let edge = 1. / max(o.s.y, 1.); let core = 1. - smoothstep(1. - edge, 1. + edge * .5, d);
  let glow = select(0., .22 * pow(max(0., 1. - d / o.s.x), 2.), o.s.x > 1.01); return vec4(o.c * (core + glow), 1.); }`, 'one', false);
  const tiles = draw(VIEW + QUAD + `
@group(0) @binding(1) var<storage, read> lv: array<f32>; @group(0) @binding(2) var tex: texture_2d<f32>; @group(0) @binding(3) var sm: sampler;
struct O { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) @interpolate(flat) c: vec4<f32>, @location(2) @interpolate(flat) a: f32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> O { var o: O; let k = n % ${PATCHES}; let g = vec2(f32(k % ${G}), f32(k / ${G})); let last = n >= ${PATCHES}; o.a = select(v.ends.x, v.ends.y, last);
  if (o.a < .02) { o.p = vec4(2., 2., 2., 1.); return o; }
  let c = (g + .5 + Q[i] * .46) / ${G}.; o.p = v.m * vec4(select(0., ${XEND.toFixed(3)}, last), (.5 - c.y) * ${HI}., (c.x - .5) * ${HI}., 1.); o.uv = c;
  let b = ${DOTS} + k * 4; o.c = vec4(lv[b], lv[b + 1], lv[b + 2], select(0., 1., last)); return o; }
@fragment fn fs(o: O) -> @location(0) vec4<f32> { let t = textureSampleLevel(tex, sm, o.uv, 0.).rgb; return vec4(select(t, o.c.rgb * .92, o.c.a > .5) * o.a, 1.); }`, 'zero', true);
  const wiresDraw = draw(VIEW + QUAD + `struct S { a: vec4<f32>, b: vec4<f32> }; @group(0) @binding(1) var<storage, read> ln: array<S>;
struct O { @builtin(position) p: vec4<f32>, @location(0) t: vec2<f32>, @location(1) @interpolate(flat) c: vec3<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> O { var o: O; let s = ln[n]; let q = Q[i]; let a = v.m * vec4(s.a.xyz, 1.); let b = v.m * vec4(s.b.xyz, 1.);
  if (a.w < .05 || b.w < .05) { o.p = vec4(2., 2., 2., 1.); return o; }
  let d = normalize((b.xy / b.w - a.xy / a.w) / v.px + vec2(1e-5, 0.)); let e = select(a, b, q.x > 0.); o.p = e + vec4(vec2(-d.y, d.x) * q.y * 1.5 * v.px * e.w, 0., 0.);
  o.t = vec2(q.x * .5 + .5, q.y); o.c = select(vec3(.62, .72, .85), vec3(1., .66, .22), s.b.w > .5) * (.18 + .62 * s.a.w); return o; }
@fragment fn fs(o: O) -> @location(0) vec4<f32> { return vec4(o.c * (.35 + .65 * o.t.x) * (1. - o.t.y * o.t.y), 1.); }`, 'one', false);
  const tex = device.createTexture({ size: [SHOW, SHOW], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
  const gDots = E.bind(dots, { 0: uniBuf, 1: posBuf, 2: level, 3: conn, 4: whole, 5: offs }), gWires = E.bind(wiresDraw, { 0: uniBuf, 1: lineBuf });
  const gTiles = device.createBindGroup({ layout: tiles.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniBuf } }, { binding: 1, resource: { buffer: level } }, { binding: 2, resource: tex.createView() }, { binding: 3, resource: device.createSampler({ magFilter: 'linear', minFilter: 'linear' }) }] });

  let queue = [], fresh = 0, done = false, lastKey = '', clock = 0, tick = -1, per_ = 4, slowAvg = 16, picking = false, aimed = false, reading = false, links = [], linkCount = 0, wireJob = 0, baseKey = '', gWhole = null;
  const net = {
    E, kind, lift: 0, xA, xN, blocks: BLOCKS, heads: HEADS, cells: M, end: XEND, size: PATCHES, grid: G, onDone: () => {},
    onPick: () => {}, onProbe: () => {}, onInput: () => {},
    // what is on show; the page changes these
    layers: new Set(), parts: [true, true], patch: -1, hover: null, pin: null, wired: false, peek: false, slow: false, mouse: null, stand: undefined, average: time && T > PATCHES ? 'this moment' : mean ? 'the whole photo' : null, moment: 0, frame: 0, compare: false, based: false, cutNo: 0,
    stop() { queue = []; net.sub = net.upTo = 0; net.out = done = false; },
    // for tools/saved_make.html: works out every level as it is for the chosen patch and moment
    target, dots: DOTS, levels(p) { if (!given) E.embedPass(p); per.forEach((g, l) => { if (!given) E.blockPass(p, l); E.run(p, [[readHeads, g.h, 1, HEADS], [readNeurons, g.n, M / 256]]); }); if (!given) E.finalPass(p); E.run(p, [[readOut, gOut, 1]]); },
    dot: (i) => { const l = Math.floor(i / B), k = i % B; return k < A ? { l, mode: 2, at: Math.floor(k / PATCHES), dot: i } : { l, mode: 1, at: k - A, dot: i }; },
    place(d) { const s = sheets[Math.floor(d.dot / B) * 2 + (d.mode === 1 ? 1 : 0)]; if (d.mode === 1) return [0, 1, 2].map((k) => pos[d.dot * 4 + k] + s[k]); const c = (d.l * B + d.at * PATCHES) * 4; return [pos[c] + s[0], pos[c + 1] + s[1] - (G / 2 - .5) * ap, pos[c + 2] + s[2] + (G / 2 - .5) * ap]; },
    shown: (l) => !net.layers.size || net.layers.has(l),
    sheet: (l) => [xA(l) + sheets[l * 2][0], xN(l) + sheets[l * 2 + 1][0]],
    async model(dir, usual_) { const c = dir ? new Float32Array(await (await fetch(dir + 'pca.bin')).arrayBuffer()) : pca; await E.attention(dir); device.queue.writeBuffer(pcaBuf, 0, c); usual = usual_ ?? USUAL; if (net.wired) await net.wire(net.pin); }, joins: !!links_,
    send() { const p = net.hover ?? net.pin; ctl[0] = net.patch; ctl[1] = p ? p.mode : -1; ctl[2] = p ? p.at : 0; ctl[3] = time ? net.moment : E.last ?? 0; device.queue.writeBuffer(ctlBuf, 0, ctl); },
    // the neurons this one pushes hardest, and those that push it hardest; with links.js also the heads, and all of it for a head
    async wire(d) {
      const job = ++wireJob; linkCount = 0; links = []; net.wired = false; if (!d || (d.mode !== 1 && !links_) || !wires) return null; let w, looks = null;
      if (links_) { const r = await links_(d); if (job !== wireJob) return null; w = r.cells; looks = r.looks; } else {
      const enc = device.createCommandEncoder(), p = enc.beginComputePass();
      for (let m = 0; m < BLOCKS; m++) if (m !== d.l) { const fwd = m > d.l ? 1 : 0; E.run(p, [[wires, E.bind(wires, { 0: mk(new Uint32Array([d.at, m, fwd, 0]), U.UNIFORM), 1: E.weights[fwd ? d.l : m], 2: E.weights[fwd ? m : d.l], 3: wireOut }), M / 64]]); }
      p.end(); device.queue.submit([enc.finish()]); w = new Float32Array(await E.read(wireOut)); if (job !== wireJob) return null; }
      const top = (a, b, scaled) => { const c = []; for (let m = a; m < b; m++) for (let j = 0; j < M; j++) { const r = (m * M + j) * 4, s = w[m * M + j] * (scaled ? Math.max(0, range[r] + range[r + 1]) : 1); if (s > 0) c.push([s, m, j]); } c.sort((x, y) => y[0] - x[0]); return c.slice(0, 24).map(([s, m, j]) => ({ s: s / c[0][0], d: net.dot(m * B + A + j) })); };
      const best = (a, b, scaled) => { const c = []; for (let m = a; looks && m < b; m++) for (let h = 0; h < HEADS; h++) c.push([looks[m * HEADS + h] * (scaled ? usual[m * HEADS + h] : 1), m, h]); c.sort((x, y) => y[0] - x[0]); return c.slice(0, 8).map(([s, m, h]) => ({ s: s / c[0][0], d: { l: m, mode: 2, at: h, dot: m * B + h * PATCHES } })); };
      // in a block the heads come before the neurons
      const same = d.mode === 1 ? 0 : 1, into = [...top(0, d.l, true), ...best(0, d.l + 1 - same, true)], out = [...top(d.l + 1 - same, BLOCKS, false), ...best(d.l + 1, BLOCKS, false)], lit = new Float32Array(DOTS), light = (k, v, w) => { if (k.mode === 1) lit[k.dot] = v; else lit.fill(w, (k.l * B) + k.at * PATCHES, k.l * B + (k.at + 1) * PATCHES); }; light(d, 1.4, 1);
      for (const k of [...into, ...out]) light(k.d, .45 + .75 * k.s, .3 + .4 * k.s); device.queue.writeBuffer(conn, 0, lit);
      links = [...into.map((k) => ({ a: k.d, b: d, s: k.s, out: 0 })), ...out.map((k) => ({ a: d, b: k.d, s: k.s, out: 1 }))]; net.wired = true; return { into: into.length, out: out.length };
    },
    // one frame: some blocks of the model, then easing and picking. Returns true while the model is working
    think(enc, dt, key, live, paint) {
      clock += dt; slowAvg += (dt * 1000 - slowAvg) * .05; per_ = slowAvg > 21 ? 2 : slowAvg < 17.5 ? 4 : per_;
      if (given) return net.once(enc, dt, key, paint);
      const pr = net.hover ?? net.pin, k = [key, net.patch, pr?.dot, net.cutNo].join(); if (live || !E.cuts) { net.based = false; baseKey = ''; } else if (baseKey !== `${key} ${net.patch}`) { baseKey = `${key} ${net.patch}`; net.untouched(enc, paint); } if (k !== lastKey || live) { lastKey = k; fresh = 14; }      // a still picture has settled after 14 ticks, then the model rests
      const due = !queue.length && clock - tick >= (net.slow ? .5 : .066);
      if (due && fresh) { fresh--; queue = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]; if (pr) net.readProbe(); }             // the last block first, so each reads the one before it
      if (due) tick = clock; if (net.mouse && aimed) net.readPick();
      const work = queue.splice(0, per_), p = enc.beginComputePass();
      for (const j of work) {
        if (j === 0) { paint(E, tex); E.embedPass(p); continue; }
        const l = j - 1, g = per[l]; E.blockPass(p, l); E.run(p, [[readHeads, g.h, 1, HEADS], [readNeurons, g.n, M / 256]]); if (pr?.l === l) E.run(p, [[readProbe, g.p, 1]]);
        if (l === 11) { if (net.based) E.driftPass(p); E.finalPass(p); E.run(p, [[readOut, gOut, 1]]); if (!fresh) done = true; }
      }
      net.finish(p, dt); return !!(fresh || queue.length);
    },
    // mark what is switched off in block l
    mark(l, gone) { const f = new Float32Array(B); if (gone) { for (let h = 0; h < HEADS; h++) if (gone.attn || gone.heads.has(h)) f.fill(1, h * PATCHES, (h + 1) * PATCHES); for (let i = 0; i < M; i++) if (gone.mlp || gone.cells(i)) f[A + i] = 1; } device.queue.writeBuffer(offs, l * B * 4, f); },
    // the same input through the model with nothing switched off
    untouched(enc, paint) {
      gWhole ??= per.map((g, l) => { const q = mk(new Uint32Array([l, 0, 0, 0]), U.UNIFORM); return [E.bind(readHeads, { 0: ctlBuf, 1: q, 2: E.prob, 3: whole }), E.bind(readNeurons, { 0: ctlBuf, 1: q, 2: E.act, 3: whole, 4: rangeBuf })]; });
      paint(E, tex); const p = enc.beginComputePass(); E.embedPass(p); for (let l = 0; l < BLOCKS; l++) { E.blockPass(p, l, true); E.run(p, [[readHeads, gWhole[l][0], 1, HEADS], [readNeurons, gWhole[l][1], M / 256]]); } p.end(); E.keep(enc); net.based = true;
    },
    finish(p, dt) {
      ek[0] = 1 - Math.exp(-dt * 16); ek[1] = 1 - Math.exp(-dt * (net.slow ? 5 : 7)); device.queue.writeBuffer(easeU, 0, ek); E.run(p, [[ease, gEase, Math.ceil((DOTS + ENDS) / 256)]]);
      if (net.mouse && !picking) { aimed = true; device.queue.writeBuffer(pickBuf, 0, zero); E.run(p, [[pickPipe, gPick, Math.ceil(DOTS / 256)]]); }
      p.end();
    },
    // large models: a new input goes through once, a block or so a frame; pointing at something only reads again what each block already said
    once(enc, dt, key, paint) {
      const pr = net.hover ?? net.pin, k = [net.patch, pr?.dot, time && net.moment, net.cutNo].join(); if (key !== net.went) { net.went = key; queue = Array.from({ length: BLOCKS + 1 }, (_, i) => i); net.sub = net.upTo = 0; net.out = false; net.send(); }
      const p = enc.beginComputePass(), readAt = (l) => { const g = per[l]; E.run(p, [[readHeads, g.h, 1, HEADS], [readNeurons, g.n, M / 256]]); if (pr?.l === l) { E.run(p, [[readProbe, g.p, 1]]); net.ask = 3; } };
      if (time && net.frame !== net.was) { net.was = net.frame; paint(E, tex); }
      for (let n = net.pace ?? 1; n > 0 && queue.length; n--) { const j = queue[0]; if (j === 0) { queue.shift(); paint(E, tex); E.embedPass(p); continue; }
        if (E.blockPart) { if (E.blockPart(p, j - 1, net.sub++)) continue; net.sub = 0; } else E.blockPass(p, j - 1);
        queue.shift(); readAt(j - 1); net.upTo = j; net.ease = 40; if (j === BLOCKS) { E.finalPass(p); E.run(p, [[readOut, gOut, 1]]); net.out = done = true; } }
      if (k !== lastKey) { lastKey = k; if (time) net.send(); for (let l = 0; l < net.upTo; l++) readAt(l); if (time && net.out) E.run(p, [[readOut, gOut, 1]]); net.ease = 40; } else net.ease = Math.max(0, (net.ease ?? 0) - 1);
      if (net.mouse && aimed) net.readPick(); if (net.ask && !reading && --net.ask < 2) { net.ask = 0; net.readProbe(); }
      net.finish(p, dt); return !!(queue.length || net.ease || net.ask);
    },
    // true once, when a still picture has gone all the way through
    settled() { const d = done; done = false; return d; },
    async readPick() { if (picking) return; picking = true; aimed = false; const b = new Uint32Array(await E.read(pickBuf, 4))[0]; picking = false; if (net.mouse) net.onPick(b ? net.dot(b & 0x7ffff) : null); },
    async readProbe() { if (reading) return; reading = true; const d = new Float32Array(await E.read(probe)); reading = false; if (net.hover ?? net.pin) net.onProbe(d); },
    draw(pass, m, proj, w, h, dt) {
      const one = net.layers.size === 1, both = net.parts[0] && net.parts[1], e = 1 - Math.exp(-dt * 7), slow = 1 - Math.exp(-dt * 4.5), line = one && (!net.wired || !!links_), open = line && both, cur = line ? [...net.layers][0] : 0;
      for (let l = 0; l < BLOCKS; l++) for (let k = 0; k < 2; k++) {
        const s = sheets[l * 2 + k], on = net.parts[k] && net.shown(l);     // one block alone: every block stands with its two sheets side by side, far apart in depth, so changing block moves through the network
        const goal = [(line ? (l - cur) * 7 + (net.stand !== undefined ? net.stand - xA(cur) : 0) : 0) - (open && k ? gap : 0), 0, open ? (k ? 2.2 : -2.2) : 0, on ? (net.wired && !net.peek && !k && !links_ ? .25 : 1) : 0]; for (let c = 0; c < 4; c++) s[c] += (goal[c] - s[c]) * (line ? slow : e); uni.set(s, 28 + (l * 2 + k) * 4);
      }
      const t = net.layers.size ? 0 : 1; for (const k of [0, 1]) ends[k] += (t - ends[k]) * e;
      const pick = net.hover ?? net.pin;
      uni.set(m, 0); for (let i = 0; i < 4; i++) uni[12 + i] += m[4 + i] * net.lift; uni.set([proj[0], proj[5], 2 / w, 2 / h, net.mouse ? net.mouse[0] : 9, net.mouse ? net.mouse[1] : 9, pick && pick.mode === 1 ? pick.dot : -1, -1, -1, net.wired && !net.peek ? 1 : net.compare && net.based ? -1 : 0, ends[0], ends[1]], 16); device.queue.writeBuffer(uniBuf, 0, uni);
      linkCount = 0; if (net.wired && !net.peek) { const d = new Float32Array(64 * 8); for (const k of links) if (net.shown(k.a.l) && net.shown(k.b.l) && net.parts[k.a.mode === 1 ? 1 : 0] && net.parts[k.b.mode === 1 ? 1 : 0] && linkCount < 64) { d.set([...net.place(k.a), k.s, ...net.place(k.b), k.out], linkCount++ * 8); } device.queue.writeBuffer(lineBuf, 0, d); }
      pass.setPipeline(tiles); pass.setBindGroup(0, gTiles); pass.draw(6, PATCHES * 2); if (linkCount) { pass.setPipeline(wiresDraw); pass.setBindGroup(0, gWires); pass.draw(6, linkCount); }
      pass.setPipeline(dots); pass.setBindGroup(0, gDots); pass.draw(6, DOTS);
    },
  };
  return net;
}
