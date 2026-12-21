// What a neuron or a head gets from earlier parts, and what later parts get from it, from the weights alone.
// Every part reads from the list of 768 numbers a patch carries and adds to it, so a connection is how much of what one writes the other reads.
import { O, W, M, HEADS, BLOCKS } from './engine.js?v=10';
const D = W / HEADS, ROWS = D * 3;
// how much each head usually says, block by block, measured on our photos. Weights alone say little: with this they point at the heads that matter when switched off
export const USUAL = [11.9,10.8,10.8,35.1,10.2,8.22,12.6,4.59,11.8,23.9,10.7,12.5,3.94,3.96,1.97,3.87,4.41,1.54,5.93,5.11,3.16,2.92,5.89,6.23,5.87,5.34,3.46,3.02,5.99,2.07,3.09,3.66,1.85,1.97,3.3,4.26,3.42,2.94,4.56,2.94,3.56,6.17,6.08,5.04,3.08,4.54,2.84,2.86,2.05,2.74,3.73,3.8,3.87,3.55,3.26,4.3,1.98,2.69,1.58,4.6,3.49,3.6,2.89,2.53,3.34,2.4,3.57,2.5,2.7,3.55,2.97,3.45,4.36,2.6,2.66,1.48,2.4,2.12,3.02,3.29,2.77,2.92,1.79,2.14,1.88,2.62,2.1,2.57,2.95,4.12,2.49,2.58,1.9,2.58,3.47,3.25,2.83,2.56,3.61,2.64,3.08,3.1,2.73,2.8,3.2,3.15,2.72,3.33,3.16,2.83,2.16,3.04,2.15,2.13,2.04,1.94,3.23,2.77,2.37,3.61,2.76,2.14,2.88,4.13,3.27,3.21,3.4,2.48,4.22,1.88,2.45,2.87,5.33,6.05,3.87,4.66,4.69,4.21,5.43,5.18,7.05,6.07,4.19,5.16];
const HEAD = `enable f16; struct K { head: u32, at: u32, writes: u32, rows: u32 }; @group(0) @binding(0) var<uniform> k: K; @group(0) @binding(1) var<storage, read> w: array<vec4<f16>>;
const LOOK = vec3<u32>(${O.qw}u, ${O.kw}u, ${O.vw}u);\n`;
// the part that was chosen: rows of 768 numbers, what it writes (k.writes) or what it reads, seen through the layer norm and scaled to length 1
const TAKE = HEAD + `@group(0) @binding(2) var<storage, read_write> s: array<vec4<f32>>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let r = g.x; if (r >= k.rows) { return; }
  if (k.writes == 1) { for (var e = 0u; e < ${W}; e++) { var v = 0.;
      if (k.head == 1) { let c = k.at * ${D} + r; v = f32(w[${O.ow} + e * ${W / 4} + c / 4][c % 4]) * f32(w[${O.s1} + e / 4][e % 4]); } else { v = f32(w[${O.dw} + e * ${M / 4} + k.at / 4][k.at % 4]) * f32(w[${O.s2} + e / 4][e % 4]); }
      s[r * ${W / 4} + e / 4][e % 4] = v; } return; }
  var base = ${O.uw} + k.at * ${W / 4}; var row = 0u; var many = 1u; var norm = ${O.n2w}u; if (k.head == 1) { base = LOOK[r / ${D}] + k.at * ${D * W / 4}; row = r % ${D}; many = ${D}; norm = ${O.n1w}; }
  var n = 0.; for (var i = 0u; i < many * ${W / 4}; i++) { let v = vec4<f32>(w[base + i]) * vec4<f32>(w[norm + i % ${W / 4}]); n += dot(v, v); }
  for (var i = 0u; i < ${W / 4}; i++) { s[r * ${W / 4} + i] = vec4<f32>(w[base + row * ${W / 4} + i]) * vec4<f32>(w[norm + i]) / sqrt(n + 1e-9); } }`;
// k.writes: here the parts of this block write and the chosen one reads; otherwise the other way round
const SIDE = HEAD + '@group(0) @binding(2) var<storage, read> s: array<vec4<f32>>; @group(0) @binding(3) var<storage, read_write> o: array<vec4<f32>>;\n';
const CELLS = SIDE + `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let j = g.x; var sum = vec4<f32>(); var n = vec4<f32>(1e-9); var one = vec4<f32>();
  for (var r = 0u; r < k.rows; r++) { var a = vec4<f32>();
    if (k.writes == 1) { for (var e = 0u; e < ${W}; e++) { a += s[r * ${W / 4} + e / 4][e % 4] * f32(w[${O.s2} + e / 4][e % 4]) * vec4<f32>(w[${O.dw} + e * ${M / 4} + j]); } }
    else { for (var i = 0u; i < ${W / 4}; i++) { let f = vec4<f32>(w[${O.n2w} + i]); let b = ${O.uw} + j * ${W} + i; let m = mat4x4<f32>(vec4<f32>(w[b]) * f, vec4<f32>(w[b + ${W / 4}]) * f, vec4<f32>(w[b + ${W / 2}]) * f, vec4<f32>(w[b + ${W * 3 / 4}]) * f);
      a += s[r * ${W / 4} + i] * m; if (r == 0) { n += vec4(dot(m[0], m[0]), dot(m[1], m[1]), dot(m[2], m[2]), dot(m[3], m[3])); } } }
    sum += a * a; one = a; }
  if (k.writes == 1) { n = vec4(1.); } o[j] = select(sqrt(sum / n), one * inverseSqrt(n), k.rows == 1); }`;
// one number for each head, each row and each of query, key, value: squared, to be added up
const LOOKS = SIDE + `@compute @workgroup_size(12) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let h = g.x; let r = g.y; if (r >= k.rows) { return; } var out = vec4<f32>();
  if (k.writes == 1) { var a: array<vec4<f32>, ${D / 4}>; for (var e = 0u; e < ${W}; e++) { let v = s[r * ${W / 4} + e / 4][e % 4] * f32(w[${O.s1} + e / 4][e % 4]); let b = ${O.ow} + e * ${W / 4} + h * ${D / 4}; for (var c = 0u; c < ${D / 4}; c++) { a[c] += v * vec4<f32>(w[b + c]); } }
    for (var c = 0u; c < ${D / 4}; c++) { out.x += dot(a[c], a[c]); } }
  else { for (var q = 0u; q < 3; q++) { var n = 1e-9; for (var c = 0u; c < ${D}; c++) { let b = LOOK[q] + (h * ${D} + c) * ${W / 4}; var a = 0.; for (var i = 0u; i < ${W / 4}; i++) { let v = vec4<f32>(w[b + i]) * vec4<f32>(w[${O.n1w} + i]); a += dot(v, s[r * ${W / 4} + i]); n += dot(v, v); } out[q] += a * a; } out[q] /= n; } }
  o[r * ${HEADS} + h] = out; }`;

export function createLinks(E) {
  const { device } = E, pipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  let tools = null, turn = Promise.resolve();
  // d: { l, mode: 1 = neuron or 2 = head, at }. Gives one number for every neuron and every head: before it, how much it gets from them; after it, how much they get
  const work = async (d) => {
    const q = (tools ??= { take: pipe(TAKE), cells: pipe(CELLS), looks: pipe(LOOKS), sets: [0, 1].map(() => E.buf(ROWS * W * 4)), cells_: E.buf(M * 4), looks_: E.buf(ROWS * HEADS * 16) });
    const head = d.mode === 1 ? 0 : 1, cells = new Float32Array(BLOCKS * M), looks = new Float32Array(BLOCKS * HEADS), made = [], uni = (...v) => { const b = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, new Uint32Array(v)); made.push(b); return b; };
    const pass = (...jobs) => { const enc = device.createCommandEncoder(), p = enc.beginComputePass(); E.run(p, jobs); p.end(); device.queue.submit([enc.finish()]); };
    const rows = head ? [ROWS, D] : [1, 1];       // read, written
    for (const writes of [0, 1]) pass([q.take, E.bind(q.take, { 0: uni(head, d.at, writes, rows[writes]), 1: E.weights[d.l], 2: q.sets[writes] }), rows[writes]]);
    for (let m = 0; m < BLOCKS; m++) {
      // in a block attention comes first, so a neuron also gets from the heads of its own block
      const before = m < d.l, k = uni(0, 0, before ? 1 : 0, rows[before ? 0 : 1]), set = q.sets[before ? 0 : 1];
      if (m !== d.l || head) { pass([q.cells, E.bind(q.cells, { 0: k, 1: E.weights[m], 2: set, 3: q.cells_ }), M / 256]); cells.set(new Float32Array(await E.read(q.cells_)), m * M); }
      if (m !== d.l || !head) { const own = m === d.l, n = own || before ? rows[0] : rows[1]; pass([q.looks, E.bind(q.looks, { 0: own ? uni(0, 0, 1, rows[0]) : k, 1: E.weights[m], 2: own ? q.sets[0] : set, 3: q.looks_ }), 1, n]); const f = new Float32Array(await E.read(q.looks_));
        for (let h = 0; h < HEADS; h++) { let s = 0; for (let r = 0; r < n; r++) for (let c = 0; c < 3; c++) s += f[(r * HEADS + h) * 4 + c]; looks[m * HEADS + h] = Math.sqrt(own || before ? s : s / 3); } }
    }
    made.forEach((b) => b.destroy()); return { cells, looks };
  };
  return (d) => (turn = turn.catch(() => {}).then(() => work(d)));
}
