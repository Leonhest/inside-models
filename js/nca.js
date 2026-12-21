// A neural cellular automaton on WebGPU. 80 x 80 cells with 16 numbers each; every step each cell reads its
// 3 x 3 neighbourhood and one small network (48 -> 128 -> 16), the same for all cells, says how it changes.
export const G = 80, CH = 16, HID = 128, CELLS = G * G, SHEETS = 14;      // sheets: picture, alive, 12 hidden
export const SP = .05, GAP = .95, SIDE = G * SP;
export const sheetX = (s) => (s === 0 ? -.75 : (s - 1) * GAP + .75);

const STEP = `
struct U { turn: vec2<f32>, seed: u32, all: u32 };
@group(0) @binding(0) var<uniform> u: U; @group(0) @binding(1) var<storage, read> w: array<f32>; @group(0) @binding(2) var<storage, read> x: array<f32>; @group(0) @binding(3) var<storage, read_write> y: array<f32>;
fn at(i: i32, j: i32, c: u32) -> f32 { if (i < 0 || j < 0 || i >= ${G} || j >= ${G}) { return 0.; } return x[u32(j * ${G} + i) * ${CH}u + c]; }
fn hash(a: u32) -> u32 { var v = a * 747796405u + 2891336453u; v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u; return (v >> 22u) ^ v; }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = g.x; if (n >= ${CELLS}u) { return; } let i = i32(n % ${G}u); let j = i32(n / ${G}u); var near = 0.;
  for (var a = -1; a < 2; a++) { for (var b = -1; b < 2; b++) { near = max(near, at(i + a, j + b, 3u)); } }
  let go = near > .1; if ((u.all == 0u && (hash(n ^ hash(u.seed)) & 1u) == 0u) || !go) { for (var c = 0u; c < ${CH}u; c++) { y[n * ${CH}u + c] = select(0., x[n * ${CH}u + c], go); } return; }
  var p: array<f32, ${CH * 3}>;
  for (var c = 0u; c < ${CH}u; c++) {
    let l = at(i - 1, j - 1, c); let t = at(i, j - 1, c); let r = at(i + 1, j - 1, c); let m = at(i - 1, j, c); let k = at(i + 1, j, c); let d = at(i - 1, j + 1, c); let e = at(i, j + 1, c); let f = at(i + 1, j + 1, c);
    let gx = (r + 2. * k + f - l - 2. * m - d) / 8.; let gy = (d + 2. * e + f - l - 2. * t - r) / 8.;
    p[c * 3u] = at(i, j, c); p[c * 3u + 1u] = gx * u.turn.x + gy * u.turn.y; p[c * 3u + 2u] = gy * u.turn.x - gx * u.turn.y;
  }
  var o: array<f32, ${CH}>;
  for (var h = 0u; h < ${HID}u; h++) { var s = w[${HID * CH * 3}u + h]; for (var c = 0u; c < ${CH * 3}u; c++) { s += w[h * ${CH * 3}u + c] * p[c]; } if (s > 0.) { for (var c = 0u; c < ${CH}u; c++) { o[c] += w[${HID * CH * 3 + HID}u + c * ${HID}u + h] * s; } } }
  for (var c = 0u; c < ${CH}u; c++) { y[n * ${CH}u + c] = x[n * ${CH}u + c] + o[c]; }
}`;
// a cell with no living neighbour is empty; also writes the eased copy that is drawn
const TRIM = `
struct U { turn: vec2<f32>, seed: u32, all: u32 };
@group(0) @binding(1) var<storage, read> w: array<f32>; @group(0) @binding(2) var<storage, read> x: array<f32>; @group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = g.x; if (n >= ${CELLS}u) { return; } let i = i32(n % ${G}u); let j = i32(n / ${G}u); var near = 0.;
  for (var a = -1; a < 2; a++) { for (var b = -1; b < 2; b++) { let p = i + a; let q = j + b; if (p >= 0 && q >= 0 && p < ${G} && q < ${G}) { near = max(near, x[u32(q * ${G} + p) * ${CH}u + 3u]); } } }
  for (var c = 0u; c < ${CH}u; c++) { y[n * ${CH}u + c] = select(0., x[n * ${CH}u + c], near > .1); }
}`;
const EASE = `@group(0) @binding(0) var<uniform> k: vec4<f32>; @group(0) @binding(1) var<storage, read> x: array<f32>; @group(0) @binding(2) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let n = g.x; if (n < ${CELLS * CH}u) { y[n] += (x[n] - y[n]) * k.x; } }`;
const BRUSH = `struct B { a: vec2<f32>, b: vec2<f32>, r: f32, plant: f32, p0: f32, p1: f32 };
@group(0) @binding(0) var<uniform> b: B; @group(0) @binding(1) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let n = g.x; if (n >= ${CELLS}u) { return; } let q = vec2<f32>(f32(n % ${G}u), f32(n / ${G}u)) + .5;
  if (b.plant > .5) { if (all(floor(q) == floor(b.a))) { for (var c = 0u; c < ${CH}u; c++) { x[n * ${CH}u + c] = select(0., 1., c > 2u); } } return; }
  let d = b.b - b.a; let t = clamp(dot(q - b.a, d) / max(dot(d, d), 1e-4), 0., 1.); if (distance(q, b.a + d * t) < b.r) { for (var c = 0u; c < ${CH}u; c++) { x[n * ${CH}u + c] = 0.; } } }`;
const DRAW = `struct V { m: mat4x4<f32>, scale: vec2<f32>, px: vec2<f32>, cell: f32, focus: f32, solo: f32, hidden: f32, mid: f32, p0: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var<uniform> v: V; @group(0) @binding(1) var<storage, read> x: array<f32>; @group(0) @binding(2) var<storage, read> w: array<f32>; @group(0) @binding(3) var<storage, read> place: array<vec4<f32>>;
const Q = array<vec2<f32>, 6>(vec2(-1., -1.), vec2(1., -1.), vec2(-1., 1.), vec2(-1., 1.), vec2(1., -1.), vec2(1., 1.));
struct O { @builtin(position) p: vec4<f32>, @location(0) q: vec2<f32>, @location(1) @interpolate(flat) c: vec4<f32>, @location(2) @interpolate(flat) r: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) n: u32) -> O {
  var o: O; let s = n / ${CELLS}u; let i = n % ${CELLS}u; let at = place[s]; var size = ${SP * .5}; var c = vec4<f32>(); let k = i * ${CH}u; let here = v.focus * select(0., 1., f32(i) == v.cell);
  if (s == 0u) { let a = clamp(x[k + 3u], 0., 1.); let rgb = clamp(vec3(x[k], x[k + 1u], x[k + 2u]), vec3(0.), vec3(1.)); c = vec4(rgb + .05 * a, a); size *= .35 + .62 * a; if (a < .04) { c = vec4(vec3(.1), .0); size *= .8; } }
  else { let ch = s + 2u; let z = x[k + ch] / max(w[${HID * CH * 3 + HID + CH * HID}u + ch], .05); let l = clamp(abs(z), 0., 1.6); let gold = vec3(1., .66, .2); let blue = vec3(.3, .55, 1.); c = vec4(mix(select(blue, gold, z > 0.), vec3(1.), smoothstep(.9, 1.6, l) * .6) * (.035 + pow(l, 1.25) * .8), 0.); size *= .4 + .55 * min(l, 1.2); }
  c *= at.w * mix(1., .28, v.focus * (1. - here)); if (here > 0.) { size = ${SP * .9}; c = vec4(max(c.rgb, vec3(.55)) * 1.1 * at.w, 0.); if (s == 0u) { c = vec4(1., 1., 1., 1.); } }
  let q = vec3(at.x, (39.5 - f32(i / ${G}u)) * ${SP}, (f32(i % ${G}u) - 39.5) * ${SP} + at.z); o.p = v.m * vec4(q, 1.); if (at.w < .01 || o.p.w < .2) { o.p = vec4(2., 2., 2., 1.); return o; }
  let h = max(size * v.scale, .75 * v.px * o.p.w); o.p += vec4(Q[vi] * h, 0., 0.); o.q = Q[vi]; o.r = h.y / o.p.w / v.px.y; o.c = c; return o; }
@fragment fn fs(o: O) -> @location(0) vec4<f32> { let r = length(o.q); let a = 1. - smoothstep(1. - 1.2 / max(o.r, 1.2), 1., r); return vec4(o.c.rgb * a * select(1. - .2 * r * r, 1., o.c.a > .5), o.c.a * a); }`;

export async function createAutomaton(device, format) {
  const U = GPUBufferUsage, mk = (n, u = U.STORAGE) => device.createBuffer({ size: n, usage: u | U.COPY_DST | U.COPY_SRC }), bytes = CELLS * CH * 4;
  const A = mk(bytes), B = mk(bytes), S = mk(bytes), W = mk((HID * CH * 3 + HID + CH * HID + CH) * 4), uB = mk(16, U.UNIFORM), kB = mk(16, U.UNIFORM), bB = mk(32, U.UNIFORM), vB = mk(112, U.UNIFORM), pB = mk(SHEETS * 16);
  const comp = (code) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }) } }), bind = (p, l) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: Object.entries(l).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) });
  const [step, trim, ease, brush] = await Promise.all([STEP, TRIM.replace('@group(0) @binding(1) var<storage, read> w: array<f32>; ', ''), EASE, BRUSH].map(comp));
  const gStep = bind(step, { 0: uB, 1: W, 2: A, 3: B }), gTrim = bind(trim, { 2: B, 3: A }), gEase = bind(ease, { 0: kB, 1: A, 2: S }), gBrush = bind(brush, { 0: bB, 1: A });
  const module = device.createShaderModule({ code: DRAW }), mix = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
  const pipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format, blend: { color: mix, alpha: mix } }] }, primitive: { topology: 'triangle-list' }, multisample: { count: 4 } }), gDraw = bind(pipe, { 0: vB, 1: S, 2: W, 3: pB });
  const sub = (f) => { const e = device.createCommandEncoder(), p = e.beginComputePass(); f(p); p.end(); device.queue.submit([e.finish()]); }, run = (p, pl, g, n) => { p.setPipeline(pl); p.setBindGroup(0, g); p.dispatchWorkgroups(n); };
  const rules = {}, uni = new Float32Array(28), place = new Float32Array(SHEETS * 4); for (let s = 0; s < SHEETS; s++) place.set([sheetX(s), 0, 0, 1], s * 4);
  const a = {
    weights: null, steps: 0, turn: 0, solo: new Set(), cell: -1, state: new Float32Array(CELLS * CH), place,
    async use(name) { rules[name] ??= await (async () => { const r = await fetch(`assets/nca/${name}.bin?v=2`); if (!r.ok) throw new Error(name); return new Float32Array(await r.arrayBuffer()); })(); a.weights = rules[name]; device.queue.writeBuffer(W, 0, a.weights, 0, W.size / 4); },
    clear() { const z = new Float32Array(CELLS * CH); device.queue.writeBuffer(A, 0, z); a.steps = 0; }, restart() { a.clear(); a.plant(G / 2, G / 2); },
    plant(x, y) { device.queue.writeBuffer(bB, 0, new Float32Array([x, y, x, y, 0, 1, 0, 0])); sub((p) => run(p, brush, gBrush, CELLS / 64)); },
    wipe(x0, y0, x1, y1, r) { device.queue.writeBuffer(bB, 0, new Float32Array([x0, y0, x1, y1, r, 0, 0, 0])); sub((p) => run(p, brush, gBrush, CELLS / 64)); },
    step(all = false) { const d = new ArrayBuffer(16); new Float32Array(d).set([Math.cos(a.turn), Math.sin(a.turn)]); new Uint32Array(d).set([Math.random() * 4294967296, all ? 1 : 0], 2); device.queue.writeBuffer(uB, 0, d); sub((p) => { run(p, step, gStep, CELLS / 64); run(p, trim, gTrim, CELLS / 64); }); a.steps++; },
    ease(k) { device.queue.writeBuffer(kB, 0, new Float32Array([k, 0, 0, 0])); sub((p) => run(p, ease, gEase, CELLS * CH / 256)); },
    reading: false, async read() { if (a.reading) return false; a.reading = true; const r = device.createBuffer({ size: bytes, usage: U.MAP_READ | U.COPY_DST }), e = device.createCommandEncoder(); e.copyBufferToBuffer(A, 0, r, 0, bytes); device.queue.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); a.state.set(new Float32Array(r.getMappedRange())); r.destroy(); a.reading = false; return true; },
    // what one cell's network does with what it sees now (the same sums as on the GPU)
    think(n) { const w = a.weights, x = a.state, i = n % G, j = (n / G) | 0, at = (p, q, c) => (p < 0 || q < 0 || p >= G || q >= G ? 0 : x[(q * G + p) * CH + c]), p = new Float32Array(CH * 3), h = new Float32Array(HID), cs = Math.cos(a.turn), sn = Math.sin(a.turn);
      for (let c = 0; c < CH; c++) { let gx = 0, gy = 0; for (let d = -1; d < 2; d++) { const k = d ? 1 : 2; gx += k * (at(i + 1, j + d, c) - at(i - 1, j + d, c)); gy += k * (at(i + d, j + 1, c) - at(i + d, j - 1, c)); } gx /= 8; gy /= 8; p[c * 3] = at(i, j, c); p[c * 3 + 1] = gx * cs + gy * sn; p[c * 3 + 2] = gy * cs - gx * sn; }
      for (let k = 0; k < HID; k++) { let s = w[HID * CH * 3 + k]; for (let c = 0; c < CH * 3; c++) s += w[k * CH * 3 + c] * p[c]; h[k] = Math.max(0, s); } return { seen: p, fire: h, own: x.slice(n * CH, n * CH + CH) }; },
    draw(pass, m, proj, w, h, dt, focus, fromBack) {
      const e = 1 - Math.exp(-dt * 7), one = a.solo.size === 1 ? [...a.solo][0] : -1;
      for (let s = 0; s < SHEETS; s++) { place[s * 4] += (sheetX(s) - place[s * 4]) * e; place[s * 4 + 3] += ((a.solo.size && !a.solo.has(s) ? 0 : 1) - place[s * 4 + 3]) * e; } device.queue.writeBuffer(pB, 0, place);
      uni.set(m, 0); uni.set([proj[0], proj[5], 2 / w, 2 / h, a.cell, focus, one, 0], 16); device.queue.writeBuffer(vB, 0, uni); pass.setPipeline(pipe); pass.setBindGroup(0, gDraw);
      if (fromBack) pass.draw(6, SHEETS * CELLS); else { pass.draw(6, (SHEETS - 1) * CELLS, 0, CELLS); pass.draw(6, CELLS); }      // the picture covers what is behind it
    },
    async test() { a.clear(); a.plant(40, 40); const t = a.turn; a.turn = 0; for (let k = 0; k < 20; k++) a.step(true); a.turn = t; while (!(await a.read())); const o = HID * CH * 3 + HID + CH * HID + CH; let worst = 0; for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) for (let c = 0; c < CH; c++) worst = Math.max(worst, Math.abs(a.state[(j * G + i) * CH + c] - a.weights[o + (c * G + j) * G + i])); return worst; },
  };
  return a;
}
