// DINOv3 on a larger photo, for Grouping: the same weights as in engine.js, but far more patches. It keeps only what Grouping needs:
// after every block, each patch as a unit vector, and the patches most like it. Parts that are switched off stay off here too.
// A photo goes through whole at 1024 px. The 64 groceries go through one by one at 256 px, as in the ready grouping and in the store, and a dot is 2 x 2 patches.
// Patches of pure black around the products are left out.
import { LINEAR, NORM, MUTE, EO, O, W, M, BLOCKS } from './engine.js?v=12';
export const SIDE = 64, NEAR = 39; const N = SIDE * SIDE, PRE = 5, HEAD = 'enable f16;\n';
// SQ: patches along one side of a picture, TT: its tokens, HOLD: pictures at once, ROUNDS: how often until all are through
const shape = (tiles) => { const SQ = tiles ? 16 : SIDE, TT = SQ * SQ + PRE, HOLD = tiles ? 16 : 1, T = TT * HOLD, R = Math.ceil(T / 16) * 16; return { tiles, SQ, TT, HOLD, T, R, ROUNDS: tiles ? 4 : 1, YO: R * W / 4, eps: 1e-5 }; };
// the weights r of the tokens add up while the largest score so far moves, so no list of scores is needed
const ATTN = ({ T, TT, YO }) => HEAD + `
@group(0) @binding(0) var<storage, read> q: array<vec4<f16>>; @group(0) @binding(1) var<storage, read_write> a: array<vec4<f16>>; @group(0) @binding(2) var<uniform> from_: vec4<u32>;
@compute @workgroup_size(12) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let t = g.y + from_.x; if (t >= ${T}) { return; } let h = g.x * 16; let first = t / ${TT} * ${TT}; var c: array<vec4<f16>, 16>; for (var i = 0u; i < 16; i++) { c[i] = q[t * 192 + h + i]; }
  var r: array<vec4<f32>, 16>; var z = 0.; var mx = -1e9;
  for (var j = first; j < first + ${TT}; j++) { var s = 0.; let b = ${YO} + j * 192 + h; for (var i = 0u; i < 16; i++) { s += dot(vec4<f32>(c[i]), vec4<f32>(q[b + i])); } s *= .125;
    if (s > mx) { let k = exp(mx - s); z *= k; for (var i = 0u; i < 16; i++) { r[i] *= k; } mx = s; }
    let e = exp(s - mx); z += e; let v = ${2 * YO} + j * 192 + h; for (var i = 0u; i < 16; i++) { r[i] += e * vec4<f32>(q[v + i]); } }
  for (var i = 0u; i < 16; i++) { a[t * 192 + h + i] = vec4<f16>(r[i] / z); }
}`;
const ROPE = ({ TT, SQ, YO }) => HEAD + `
@group(0) @binding(0) var<storage, read_write> q: array<vec4<f16>>; @group(0) @binding(1) var<storage, read> cs: array<vec4<f32>>;
@compute @workgroup_size(12) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let t = g.y % ${TT}; if (t < ${PRE}) { return; } let p = t - ${PRE};
  for (var k = 0u; k < 2; k++) { let b = k * ${YO} + g.y * 192 + g.x * 16; for (var i = 0u; i < 8; i++) { let c = cs[p * 8 + i]; let s = cs[${SQ * SQ * 8} + p * 8 + i]; let u = vec4<f32>(q[b + i]); let v = vec4<f32>(q[b + i + 8]); q[b + i] = vec4<f16>(u * c - v * s); q[b + i + 8] = vec4<f16>(v * c + u * s); } } }`;
const JOIN = ({ TT }) => HEAD + `
@group(0) @binding(0) var<storage, read> e: array<vec4<f16>>; @group(0) @binding(1) var<storage, read> w: array<vec4<f16>>; @group(0) @binding(2) var<storage, read_write> x: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let i = g.y * 192 + g.x; let t = g.y % ${TT}; if (t < ${PRE}) { x[i] = vec4<f32>(w[${EO.dino.cls} + t * 192 + g.x]); } else { x[i] = vec4<f32>(e[i]); } }`;
const UNIT = ({ tiles, TT }) => HEAD + `
@group(0) @binding(0) var<storage, read> f: array<vec4<f16>>; @group(0) @binding(1) var<storage, read_write> u: array<vec4<f16>>; @group(0) @binding(2) var<uniform> from_: vec4<u32>; @group(0) @binding(3) var<storage, read> seen: array<f32>;
var<private> r: array<vec4<f32>, 192>; fn add(t: u32) { if (seen[from_.y + t] == 0.) { return; } let b = t * 192; var s = 1e-12; for (var i = 0u; i < 192; i++) { let v = vec4<f32>(f[b + i]); s += dot(v, v); } let k = inverseSqrt(s); for (var i = 0u; i < 192; i++) { r[i] += vec4<f32>(f[b + i]) * k; } }
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  ${tiles ? `let x = g.x % ${SIDE}; let y = g.x / ${SIDE}; let b = (y / 8 * 8 + x / 8) * ${TT} + ${PRE} + y % 8 * 32 + x % 8 * 2; add(b); add(b + 1); add(b + 16); add(b + 17);` : `add(g.x + ${PRE});`}
  var s = 1e-12; for (var i = 0u; i < 192; i++) { s += dot(r[i], r[i]); } let k = inverseSqrt(s); for (var i = 0u; i < 192; i++) { u[(g.x + from_.x) * 192 + i] = vec4<f16>(r[i] * k); } }`;
// how alike 512 patches are to all of them, four by four
const SIMS = HEAD + `
@group(0) @binding(0) var<storage, read> u: array<vec4<f16>>; @group(0) @binding(1) var<storage, read_write> y: array<vec4<f32>>; @group(0) @binding(2) var<uniform> from_: vec4<u32>;
@compute @workgroup_size(8, 4) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let o = g.x * 4; let t = g.y * 4 + from_.x; var a = vec4<f32>(); var b = vec4<f32>(); var c = vec4<f32>(); var d = vec4<f32>();
  for (var i = 0u; i < 192; i++) { let m = mat4x4<f16>(u[o * 192 + i], u[(o + 1) * 192 + i], u[(o + 2) * 192 + i], u[(o + 3) * 192 + i]); a += vec4<f32>(u[t * 192 + i] * m); b += vec4<f32>(u[(t + 1) * 192 + i] * m); c += vec4<f32>(u[(t + 2) * 192 + i] * m); d += vec4<f32>(u[(t + 3) * 192 + i] * m); }
  let r = g.y * ${N}; y[r + g.x] = a; y[r + ${N / 4} + g.x] = b; y[r + ${N / 2} + g.x] = c; y[r + ${N * 3 / 4} + g.x] = d; }`;
// for every patch, the NEAR most alike, best first: x = which, y = how alike
const KNN = `
@group(0) @binding(0) var<storage, read> s: array<f32>; @group(0) @binding(1) var<storage, read_write> o: array<vec2<f32>>; @group(0) @binding(2) var<uniform> from_: vec4<u32>;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let p = g.x + from_.x; var best: array<vec2<f32>, ${NEAR}>; for (var i = 0u; i < ${NEAR}; i++) { best[i] = vec2(0., -9.); } var worst = -9.;
  for (var j = 0u; j < ${N}; j++) { let v = s[g.x * ${N} + j]; if (v <= worst || j == p) { continue; }
    var k = ${NEAR - 1}u; while (k > 0u && best[k - 1].y < v) { best[k] = best[k - 1]; k--; } best[k] = vec2(f32(j), v); worst = best[${NEAR - 1}].y; }
  for (var i = 0u; i < ${NEAR}; i++) { o[p * ${NEAR} + i] = best[i]; } }`;

let half = null; const lut = () => { const f = new Float32Array(1), u = new Uint32Array(f.buffer), to = (v) => { f[0] = v; const s = (u[0] >>> 16) & 0x8000, e = ((u[0] >>> 23) & 255) - 112, m = u[0] & 0x7fffff; if (e <= 0) return s | (e < -10 ? 0 : ((m | 0x800000) >> (14 - e))); return s | ((e << 10) + ((m + 0x1000) >> 13)); }; return [[.485, .229], [.456, .224], [.406, .225]].map(([m, s]) => Uint16Array.from({ length: 256 }, (_, i) => to((i / 255 - m) / s))); };

export async function createBigRun(E, tiles = false) {
  const K = shape(tiles), { SQ, TT, HOLD, T, R, ROUNDS, YO } = K;
  const { device, weights, embed, bind } = E, U = GPUBufferUsage, buf = (n, u = 0) => device.createBuffer({ size: n, usage: U.STORAGE | U.COPY_DST | U.COPY_SRC | u });
  const pipe = (code, constants) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), constants } }), L = LINEAR(K), Z = NORM(K), each1 = N / ROUNDS;
  const lin = (IN, OUT, WO, BO, more = {}) => pipe(L, { IN, OUT, WO, BO: BO ?? 0, HASB: BO === undefined ? 0 : 1, ...more });
  const names = { emb: lin(W, W, EO.dino.w, EO.dino.b), n1: pipe(Z, { ADD: 0, LN: 1, NW: O.n1w, NB: O.n1b }), q: lin(W, W, O.qw, O.qb), k: lin(W, W, O.kw, undefined, { YO }), v: lin(W, W, O.vw, O.vb, { YO: 2 * YO }), rope: pipe(ROPE(K)), attn: pipe(ATTN(K)), o: lin(W, W, O.ow, O.ob), n2: pipe(Z, { ADD: 1, LN: 1, SO: O.s1, NW: O.n2w, NB: O.n2b }), up: lin(W, M, O.uw, O.ub, { GELU: 1 }), down: lin(M, W, O.dw, O.db), end: pipe(Z, { ADD: 1, LN: 0, SO: O.s2 }), fin: pipe(Z, { ADD: 0, LN: 1, NW: EO.dino.nw, NB: EO.dino.nb }), join: pipe(JOIN(K)), unit: pipe(UNIT(K)), sims: pipe(SIMS), knn: pipe(KNN), muteA: pipe(MUTE(), { C: 192 }), muteC: pipe(MUTE(), { C: 768 }) };
  const P = Object.fromEntries(await Promise.all(Object.entries(names).map(async ([k, v]) => [k, await v])));
  const table = new Float32Array(SQ * SQ * 64); for (let p = 0; p < SQ * SQ; p++) for (let i = 0; i < 32; i++) { const c = ((i < 16 ? (p / SQ) | 0 : p % SQ) + .5) / SQ * 2 - 1, a = 2 * Math.PI * c / Math.pow(100, (i % 16) / 16); table[p * 32 + i] = Math.cos(a); table[SQ * SQ * 32 + p * 32 + i] = Math.sin(a); }
  const at = (v, u = 0) => { const b = device.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }); device.queue.writeBuffer(b, 0, new Uint32Array([v, u, 0, 0])); return b; }, SLICE = 512, parts = Array.from({ length: Math.ceil(T / SLICE) }, (_, i) => at(i * SLICE)), places = Array.from({ length: ROUNDS }, (_, i) => at(i * each1, i * T));

  // pixels: size x size, 4 bytes each. each(level, { unit, near }) is called after the input and after every block. on(): false stops it. Gives which dots there are, or false
  const run = async (pixels, each, on = () => true) => {
    half ??= lut(); const own = [], mk = (n) => { const b = buf(n); own.push(b); return b; }, px = mk(R * W * 2), emb = mk(R * W * 2), xs = places.map(() => mk(R * W * 4)), mid = mk(R * W * 4), n = mk(R * W * 2), qkv = mk(3 * R * W * 2), a = mk(R * W * 2), o = mk(R * W * 2), act = mk(R * M * 2), dump = mk(R * W * 4), unit = mk(N * W * 2), sims = mk(SLICE * N * 4), near = mk(N * NEAR * 8), cs = mk(SQ * SQ * 256), seen = mk(ROUNDS * T * 4), there = new Uint8Array(N);
    try {
      const S = run.size, light = new Float32Array(ROUNDS * T), fill = (o) => { const h = new Uint16Array(R * W); for (let v = 0; v < HOLD; v++) { const k = o * HOLD + v, X = tiles ? k % 8 * 256 : 0, Y = tiles ? (k >> 3) * 256 : 0; for (let y = 0; y < SQ * 16; y++) for (let q = 0; q < SQ * 16; q++) { const p = (v * TT + PRE + (y >> 4) * SQ + (q >> 4)) * W + (y & 15) * 16 + (q & 15), i = ((Y + y) * S + X + q) * 4; for (let c = 0; c < 3; c++) { h[p + c * 256] = half[c][pixels[i + c]]; if (!tiles || pixels[i + c] > 24) light[o * T + v * TT + PRE + (y >> 4) * SQ + (q >> 4)] = 1; } } if (tiles) for (let i = 0; i < 256; i++) if (light[o * T + v * TT + PRE + i]) there[((k >> 3) * 8 + (i >> 5)) * SIDE + k % 8 * 8 + (i % 16 >> 1)] = 1; } device.queue.writeBuffer(px, 0, h); }; device.queue.writeBuffer(cs, 0, table);
      const cuts = Array.from({ length: BLOCKS }, (_, l) => { const c = E.off(l); if (!c) return null; const k = { h: mk(W * 2), c: mk(M * 2) }, e = device.createCommandEncoder(); e.copyBufferToBuffer(c.h, 0, k.h, 0, W * 2); e.copyBufferToBuffer(c.c, 0, k.c, 0, M * 2); device.queue.submit([e.finish()]); return k; });
      const rows = R / 16, go = async (list) => { const e = device.createCommandEncoder(), p = e.beginComputePass(); for (const [q, g, X, Y = 1] of list) { p.setPipeline(q); p.setBindGroup(0, g); p.dispatchWorkgroups(X, Y); } p.end(); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone(); };      // short pieces, so the page and the computer stay smooth
      const lay = (p, w, i, y, OUT = W) => [p, bind(p, { 0: w, 1: i, 2: y }), OUT / 32, rows], norm = (p, w, i, oo, z, nn) => [p, bind(p, { 0: w, 1: i, 2: oo, 3: z, 4: nn }), T];
      const read = async (b) => { const r = device.createBuffer({ size: b.size, usage: U.MAP_READ | U.COPY_DST }), e = device.createCommandEncoder(); e.copyBufferToBuffer(b, 0, r, 0, b.size); device.queue.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); const d = r.getMappedRange().slice(0); r.destroy(); return d; };
      const level = async (l) => { for (let o = 0; o < ROUNDS; o++) await go([norm(P.fin, embed, xs[o], act, dump, n), [P.unit, bind(P.unit, { 0: n, 1: unit, 2: places[o], 3: seen }), each1 / 16]]); for (let i = 0; i < N / SLICE; i++) { await go([[P.sims, bind(P.sims, { 0: unit, 1: sims, 2: parts[i] }), N / 32, SLICE / 16], [P.knn, bind(P.knn, { 0: sims, 1: near, 2: parts[i] }), SLICE / 16]]); if (!on()) return false; } const [u, k] = await Promise.all([read(unit), read(near)]); if (!on()) return false; each(l, { unit: u, near: new Float32Array(k), there }); return true; };
      for (let o = 0; o < ROUNDS; o++) { fill(o); await go([lay(P.emb, embed, px, emb), [P.join, bind(P.join, { 0: emb, 1: embed, 2: xs[o] }), 3, T]]); } device.queue.writeBuffer(seen, 0, light); if (!tiles) there.fill(1); if (!await level(0)) return false;
      for (let l = 0; l < BLOCKS; l++) { for (const x of xs) {
        const w = weights[l], c = cuts[l]; await go([norm(P.n1, w, x, o, dump, n), lay(P.q, w, n, qkv), lay(P.k, w, n, qkv), lay(P.v, w, n, qkv), [P.rope, bind(P.rope, { 0: qkv, 1: cs }), 1, T]]);
        for (const from of parts) { await go([[P.attn, bind(P.attn, { 0: qkv, 1: a, 2: from }), 1, SLICE]]); if (!on()) return false; }
        await go([...(c ? [[P.muteA, bind(P.muteA, { 0: c.h, 1: a }), 3, T]] : []), lay(P.o, w, a, o), norm(P.n2, w, x, o, mid, n), lay(P.up, w, n, act, M)]);
        await go([...(c ? [[P.muteC, bind(P.muteC, { 0: c.c, 1: act }), 12, T]] : []), lay(P.down, w, act, o), norm(P.end, w, mid, o, x, n)]);
      } if (!await level(l + 1)) return false; }
      return there;
    } finally { own.forEach((b) => b.destroy()); }
  }; run.size = tiles ? 2048 : SIDE * 16; return run;
}
