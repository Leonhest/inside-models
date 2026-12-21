// Three transformers of the same build, written directly for WebGPU, 12 blocks each: DINOv3 ViT-B/16 (224 x 224 input,
// 201 tokens) and the two halves of SigLIP 2, one for pictures (196 tokens) and one for words (64).
// Block l reads X[l] and writes X[l+1], so blocks can run one at a time and a picture
// travels through the network as a wave.
export const T = 201, W = 768, M = 3072, HEADS = 12, BLOCKS = 12, PATCHES = 196;
// T tokens, PRE of them before the patches, R rows (a multiple of 4), P of them drawn on a grid G wide
export const KINDS = {
  dino: { T, PRE: 5, R: 204, P: 196, G: 14, rope: 1, eps: 1e-5 },
  eyes: { T: 196, PRE: 0, R: 196, P: 196, G: 14, kb: 1, tanh: 1, eps: 1e-6 },
  words: { T: 64, PRE: 0, R: 64, P: 64, G: 8, kb: 1, tanh: 1, eps: 1e-6 },
};

// place of each weight inside a block's file, in vec4 units (see tools/live_weights.py)
export const O = {}; { let at = 0; for (const [n, s] of [['n1w', W], ['n1b', W], ['qw', W * W], ['qb', W], ['kw', W * W], ['vw', W * W], ['vb', W], ['ow', W * W], ['ob', W], ['s1', W], ['n2w', W], ['n2b', W], ['uw', W * M], ['ub', M], ['dw', W * M], ['db', W], ['s2', W]]) { O[n] = at / 4; at += s; } O.kb = at / 4; }
export const EO = { dino: { w: 0, b: W * W / 4, cls: (W * W + W) / 4, nw: (W * W + W * 6) / 4, nb: (W * W + W * 7) / 4 } };
{ let at = 0; const put = (list) => { const o = {}; at = 0; for (const [n, s] of list) { o[n] = at / 4; at += s; } return o; }, sq = W * W;
  EO.eyes = put([['w', sq], ['b', W], ['pos', 196 * W], ['nw', W], ['nb', W], ['hk', sq], ['hkb', W], ['hv', sq], ['hvb', W], ['ho', sq], ['hob', W], ['hnw', W], ['hnb', W], ['hu', W * M], ['hub', M], ['hd', W * M], ['hdb', W], ['ask', W]]);
  EO.words = put([['pos', 64 * W], ['nw', W], ['nb', W], ['hw', sq], ['hb', W]]); }

const HEAD = 'enable f16;\n';
export const LINEAR = (K) => HEAD + `
@group(0) @binding(0) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f16>>;
override IN: u32; override OUT: u32; override WO: u32; override BO: u32; override HASB: bool = true; override YO: u32 = 0; override GELU: bool = false; override TANH: bool = false;
fn erf(a: vec4<f32>) -> vec4<f32> { let z = abs(a); let t = 1. / (1. + .3275911 * z);
  return sign(a) * (1. - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * exp(-z * z)); }
fn act(a: vec4<f32>) -> vec4<f16> { if (TANH) { return vec4<f16>(.5 * a * (1. + tanh(clamp(.7978845608 * (a + .044715 * a * a * a), vec4(-20.), vec4(20.))))); } if (GELU) { return vec4<f16>(.5 * a * (1. + erf(a * .70710678))); } return vec4<f16>(a); }
@compute @workgroup_size(8, 4) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let o = g.x * 4; let t = g.y * 4; if (t >= ${K.R}) { return; } var a = vec4<f32>(); var b = vec4<f32>(); var c = vec4<f32>(); var d = vec4<f32>();
  for (var i = 0u; i < IN / 4; i++) {
    let m = mat4x4<f16>(w[WO + o * IN / 4 + i], w[WO + (o + 1) * IN / 4 + i], w[WO + (o + 2) * IN / 4 + i], w[WO + (o + 3) * IN / 4 + i]);
    a += vec4<f32>(x[t * IN / 4 + i] * m); b += vec4<f32>(x[(t + 1) * IN / 4 + i] * m); c += vec4<f32>(x[(t + 2) * IN / 4 + i] * m); d += vec4<f32>(x[(t + 3) * IN / 4 + i] * m);
  }
  if (HASB) { let q = vec4<f32>(w[BO + g.x]); a += q; b += q; c += q; d += q; }
  y[YO + t * OUT / 4 + g.x] = act(a); y[YO + (t + 1) * OUT / 4 + g.x] = act(b); y[YO + (t + 2) * OUT / 4 + g.x] = act(c); y[YO + (t + 3) * OUT / 4 + g.x] = act(d);
}`;
// next = x + o * scale (when ADD), then layer norm of it into n
export const NORM = (K) => HEAD + `
@group(0) @binding(0) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> o: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> z: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> n: array<vec4<f16>>;
override ADD: bool; override LN: bool; override SO: u32 = 0; override NW: u32 = 0; override NB: u32 = 0;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var r: array<vec4<f32>, 192>; var s = 0.; let t = g.x * 192;
  for (var i = 0u; i < 192; i++) { var v = x[t + i]; if (ADD) { v += vec4<f32>(o[t + i]) * vec4<f32>(w[SO + i]); z[t + i] = v; } r[i] = v; s += dot(v, vec4(1.)); }
  if (!LN) { return; }
  let mean = s / 768.; var q = 0.; for (var i = 0u; i < 192; i++) { let v = r[i] - mean; q += dot(v, v); }
  let k = inverseSqrt(q / 768. + ${K.eps});
  for (var i = 0u; i < 192; i++) { n[t + i] = vec4<f16>((r[i] - mean) * k * vec4<f32>(w[NW + i]) + vec4<f32>(w[NB + i])); }
}`;
const ROPE = (K) => HEAD + `
@group(0) @binding(0) var<storage, read_write> q: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> cs: array<vec4<f32>>;      // 196 x 8 cos, then 196 x 8 sin
@compute @workgroup_size(12) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let p = g.y; for (var k = 0u; k < 2; k++) { let b = k * ${K.R * 192} + (p + 5) * 192 + g.x * 16;
    for (var i = 0u; i < 8; i++) { let c = cs[p * 8 + i]; let s = cs[1568 + p * 8 + i]; let u = vec4<f32>(q[b + i]); let v = vec4<f32>(q[b + i + 8]);
      q[b + i] = vec4<f16>(u * c - v * s); q[b + i + 8] = vec4<f16>(v * c + u * s); } }
}`;
const ATTN = (K) => HEAD + `
@group(0) @binding(0) var<storage, read> q: array<vec4<f16>>;       // q, k, v one after another
@group(0) @binding(1) var<storage, read_write> a: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> pr: array<f32>;      // attention of head, from token, to token
@compute @workgroup_size(12) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let h = g.x; let t = g.y; var p: array<f32, ${K.T}>; var mx = -1e9; var c: array<vec4<f32>, 16>;
  for (var i = 0u; i < 16; i++) { c[i] = vec4<f32>(q[t * 192 + h * 16 + i]); }
  for (var j = 0u; j < ${K.T}; j++) { var s = 0.; let b = ${K.R * 192} + j * 192 + h * 16; for (var i = 0u; i < 16; i++) { s += dot(c[i], vec4<f32>(q[b + i])); } s *= .125; p[j] = s; mx = max(mx, s); }
  var z = 0.; for (var j = 0u; j < ${K.T}; j++) { p[j] = exp(p[j] - mx); z += p[j]; }
  var r: array<vec4<f32>, 16>;
  for (var j = 0u; j < ${K.T}; j++) { let e = p[j] / z; pr[(h * ${K.T} + t) * ${K.T} + j] = e; let b = ${2 * K.R * 192} + j * 192 + h * 16; for (var i = 0u; i < 16; i++) { r[i] += e * vec4<f32>(q[b + i]); } }
  for (var i = 0u; i < 16; i++) { a[t * 192 + h * 16 + i] = vec4<f16>(r[i]); }
}`;

// switching parts off: what a head or a neuron says is multiplied by 0. The constant that each layer adds to every token (its bias) stays, so a layer that is off is the same as all its heads or neurons off
export const MUTE = () => HEAD + `@group(0) @binding(0) var<storage, read> k: array<vec4<f16>>; @group(0) @binding(1) var<storage, read_write> y: array<vec4<f16>>; override C: u32;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < C) { y[g.y * C + g.x] *= k[g.x]; } }`;
const HUSH = (K) => HEAD + `@group(0) @binding(0) var<storage, read> k: array<vec4<f16>>; @group(0) @binding(1) var<storage, read_write> p: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < ${K.T * K.T} && k[g.y * 16].x == 0.) { p[g.y * ${K.T * K.T} + g.x] = 0.; } }`;
// how alike every token is to the same token in the untouched model (cosine), both after the model's own last norm
const DRIFT = (K) => HEAD + `@group(0) @binding(0) var<storage, read> w: array<vec4<f16>>; @group(0) @binding(1) var<storage, read> x: array<vec4<f32>>; @group(0) @binding(2) var<storage, read> z: array<vec4<f32>>; @group(0) @binding(3) var<storage, read_write> o: array<f32>;
override NW: u32; override NB: u32; override AT: u32;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let t = g.x * 192; var m = vec2<f32>(); var q = vec2<f32>();
  for (var i = 0u; i < 192; i++) { m += vec2(dot(x[t + i], vec4(1.)), dot(z[t + i], vec4(1.))) / 768.; }
  for (var i = 0u; i < 192; i++) { let a = x[t + i] - m.x; let b = z[t + i] - m.y; q += vec2(dot(a, a), dot(b, b)); }
  let k = inverseSqrt(q / 768. + ${K.eps}); var s = vec3<f32>();
  for (var i = 0u; i < 192; i++) { let c = vec4<f32>(w[NW + i]); let d = vec4<f32>(w[NB + i]); let a = (x[t + i] - m.x) * k.x * c + d; let b = (z[t + i] - m.y) * k.y * c + d; s += vec3(dot(a, b), dot(a, a), dot(b, b)); }
  o[AT + g.x] = s.x / sqrt(s.y * s.z); }`;

export async function createEngine(device, base = 'assets/live/', progress = () => {}, kind = 'dino') {
  const K = KINDS[kind], { T, R } = K, E = EO[kind], isPic = kind !== 'words'; let top = null;
  const U = GPUBufferUsage, buf = (bytes, extra = 0) => device.createBuffer({ size: bytes, usage: U.STORAGE | U.COPY_DST | U.COPY_SRC | extra });
  const own = [], swaps = {};                                // q, k and v as they came, to go back to after a swap
  let done = 0; const load = async (f) => { const r = await fetch(base + f); if (!r.ok) throw new Error(f); const d = await r.arrayBuffer(); if (f[0] === 'b' && kind === 'dino') own[+f.slice(1, 3)] = d.slice(O.qw * 8, O.ow * 8); const b = buf(Math.ceil(d.byteLength / 16) * 16); if (kind !== 'dino' && f === 'embed.bin') top = d; device.queue.writeBuffer(b, 0, d); progress(++done / 13); return b; };
  const files = ['embed.bin', ...Array.from({ length: 12 }, (_, l) => `b${String(l).padStart(2, '0')}.bin`)], got = [];
  await Promise.all([0, 1, 2].map(async (k) => { for (let i = k; i < 13; i += 3) got[i] = await load(files[i]); }));   // three at a time
  const [embed, ...weights] = got;

  const X = Array.from({ length: 13 }, () => buf(R * W * 4)), mid = buf(R * W * 4), n = buf(R * W * 2), qkv = buf(3 * R * W * 2), a = buf(R * W * 2), o = buf(R * W * 2), act = buf(R * M * 2), prob = buf(HEADS * T * T * 4), px = buf(R * W * 2), emb = buf(R * W * 2), fin = buf(R * W * 2), dump = buf(R * W * 4);
  const cs = buf(196 * 64 * 4), table = new Float32Array(196 * 64);
  for (let p = 0; p < 196; p++) for (let i = 0; i < 32; i++) {
    const c = i < 16 ? (((p / 14) | 0) + 0.5) / 14 * 2 - 1 : ((p % 14) + 0.5) / 14 * 2 - 1, ang = 2 * Math.PI * c / Math.pow(100, (i % 16) / 16);
    table[p * 32 + i] = Math.cos(ang); table[196 * 32 + p * 32 + i] = Math.sin(ang);
  }
  device.queue.writeBuffer(cs, 0, table);

  const mods = new Map(), pipe = (code, constants) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: mods.get(code) ?? mods.set(code, device.createShaderModule({ code: code(K) })).get(code), constants } });
  const lin = (IN, OUT, WO, BO, more = {}) => pipe(LINEAR, { IN, OUT, WO, BO: BO ?? 0, HASB: BO === undefined ? 0 : 1, ...more });
  const YO = R * W / 4;
  const P = Object.fromEntries(await Promise.all(Object.entries({
    emb: isPic ? lin(W, W, E.w, E.b) : null, n1: pipe(NORM, { ADD: 0, LN: 1, NW: O.n1w, NB: O.n1b }), q: lin(W, W, O.qw, O.qb), k: lin(W, W, O.kw, K.kb ? O.kb : undefined, { YO }), v: lin(W, W, O.vw, O.vb, { YO: 2 * YO }),
    rope: K.rope ? pipe(ROPE) : null, attn: pipe(ATTN), o: lin(W, W, O.ow, O.ob), n2: pipe(NORM, { ADD: 1, LN: 1, SO: O.s1, NW: O.n2w, NB: O.n2b }), up: lin(W, M, O.uw, O.ub, K.tanh ? { TANH: 1 } : { GELU: 1 }), down: lin(M, W, O.dw, O.db),
    end: pipe(NORM, { ADD: 1, LN: 0, SO: O.s2 }), fin: pipe(NORM, { ADD: 0, LN: 1, NW: E.nw, NB: E.nb }),
  }).map(async ([k, v]) => [k, await v])));
  const bind = (p, list) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: Object.entries(list).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) });
  const L = (p, w, x, y) => [p, bind(p, { 0: w, 1: x, 2: y })], rows = R / 16;
  const norm = (p, w, x, oo, z, nn) => [p, bind(p, { 0: w, 1: x, 2: oo, 3: z, 4: nn }), T];
  const steps = weights.map((w, l) => [
    norm(P.n1, w, X[l], o, dump, n), [...L(P.q, w, n, qkv), W / 32, Math.ceil(rows)], [...L(P.k, w, n, qkv), W / 32, Math.ceil(rows)], [...L(P.v, w, n, qkv), W / 32, Math.ceil(rows)],
    ...(K.rope ? [[P.rope, bind(P.rope, { 0: qkv, 1: cs }), 1, 196]] : []), [P.attn, bind(P.attn, { 0: qkv, 1: a, 2: prob }), 1, T], [...L(P.o, w, a, o), W / 32, Math.ceil(rows)],
    norm(P.n2, w, X[l], o, mid, n), [...L(P.up, w, n, act), M / 32, Math.ceil(rows)], [...L(P.down, w, act, o), W / 32, Math.ceil(rows)], norm(P.end, w, mid, o, X[l + 1], n),
  ]);
  const cut = Array.from({ length: 12 }, () => null); let same = null, muteA, muteC, hush;
  const mask = (n, keep) => { const d = new Uint16Array(n); for (let i = 0; i < n; i++) d[i] = keep(i) ? 0x3c00 : 0; const b = buf(n * 2); device.queue.writeBuffer(b, 0, d); return b; };
  async function drifting() { const old = X.slice(1).map(() => buf(R * W * 4)), out = buf(12 * T * 4); const list = await Promise.all(old.map(async (z, l) => { const p = await pipe(DRIFT, { NW: E.nw, NB: E.nb, AT: l * T }); return [p, bind(p, { 0: embed, 1: X[l + 1], 2: z, 3: out }), T]; })); return { old, out, list }; }
  const finStep = norm(P.fin, embed, X[12], o, dump, fin), embStep = isPic ? [...L(P.emb, embed, px, emb), W / 32, Math.ceil(rows)] : null;
  const run = (pass, list) => { for (const [p, g, x, y = 1] of list) { pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(x, y); } };

  // X[0] = [summary token, 4 register tokens, patches]; the patch rows are converted to f32 here
  const join = !isPic ? null : await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: HEAD + `
    @group(0) @binding(0) var<storage, read> e: array<vec4<f16>>; @group(0) @binding(1) var<storage, read> w: array<vec4<f16>>; @group(0) @binding(2) var<storage, read_write> x: array<vec4<f32>>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { ${kind === 'eyes' ? `x[g.y * 192 + g.x] = vec4<f32>(e[g.y * 192 + g.x]) + vec4<f32>(w[${E.pos} + g.y * 192 + g.x]); return;` : ''} if (g.y < 5) { x[g.y * 192 + g.x] = vec4<f32>(w[${E.cls ?? 0} + g.y * 192 + g.x]); } else { x[g.y * 192 + g.x] = vec4<f32>(e[(g.y - 5) * 192 + g.x]); } }` }) } });
  const joinStep = !isPic ? null : [join, bind(join, { 0: emb, 1: embed, 2: X[0] }), 3, T];

  const half = new Uint16Array(196 * W), f = new Float32Array(1), u = new Uint32Array(f.buffer);
  const toHalf = (v) => { f[0] = v; const s = (u[0] >>> 16) & 0x8000, e = ((u[0] >>> 23) & 255) - 112, m = u[0] & 0x7fffff; if (e <= 0) return s | (e < -10 ? 0 : ((m | 0x800000) >> (14 - e))); return s | ((e << 10) + ((m + 0x1000) >> 13)); };
  const LUT = (kind === 'dino' ? [[.485, .229], [.456, .224], [.406, .225]] : [[.5, .5], [.5, .5], [.5, .5]]).map(([m, s]) => Uint16Array.from({ length: 256 }, (_, i) => toHalf((i / 255 - m) / s)));
  // the top of SigLIP 2: one answer for the picture, and one for every patch as if it were the whole picture
  const fromHalf = (h) => { const e = (h >> 10) & 31, m = h & 1023, g = h & 32768 ? -1 : 1; return e === 0 ? g * m * 2 ** -24 : g * (1 + m / 1024) * 2 ** (e - 15); }, floats = (b) => Float32Array.from(new Uint16Array(b), fromHalf), unit = (v) => { let n = 0; for (const a of v) n += a * a; n = 1 / Math.sqrt(n); return v.map((a) => a * n); };
  const wt = top ? new Uint16Array(top) : null, part = (n, len) => Float32Array.from(wt.subarray(E[n] * 4, E[n] * 4 + len), fromHalf), tanhGelu = (x) => .5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + .044715 * x ** 3)));
  const times = (w, b, x, n, m) => { const y = new Float32Array(m); for (let o = 0; o < m; o++) { let s = b[o]; for (let i = 0; i < n; i++) s += w[o * n + i] * x[i]; y[o] = s; } return y; }; let H = null;
  let crown = null; if (kind === 'eyes') { const hk = buf(R * W * 2), hv = buf(R * W * 2), ho = buf(R * W * 2), hof = buf(R * W * 4), hn = buf(R * W * 2), hu = buf(R * M * 2), hd = buf(R * W * 2), q = async (IN, OUT, w, b, x, y, more) => [...L(await lin(IN, OUT, E[w], E[b], more), embed, x, y), OUT / 32, Math.ceil(rows)], wide = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: HEAD + `@group(0) @binding(0) var<storage, read> a: array<vec4<f16>>; @group(0) @binding(1) var<storage, read_write> b: array<vec4<f32>>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let i = g.y * 192 + g.x; b[i] = vec4<f32>(a[i]); }` }) } }), hp = await pipe(NORM, { ADD: 0, LN: 1, NW: E.hnw, NB: E.hnb });
    crown = { hk, hv, ho, hd, list: [await q(W, W, 'hk', 'hkb', fin, hk), await q(W, W, 'hv', 'hvb', fin, hv), await q(W, W, 'ho', 'hob', hv, ho), [wide, bind(wide, { 0: ho, 1: hof }), 3, R], norm(hp, embed, hof, o, dump, hn), await q(W, M, 'hu', 'hub', hn, hu, { TANH: 1 }), await q(M, W, 'hd', 'hdb', hu, hd)] }; }
  return {
    device, K, kind, X, steps, dbg: { n, qkv, a, o, mid, prob, act, cs }, act, prob, fin, weights, embed, buf, bind, run,
    // rgba: 224 x 224 pixels, 4 bytes each
    input(rgba) {
      for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) { const p = ((y >> 4) * 14 + (x >> 4)) * W + (y & 15) * 16 + (x & 15), i = (y * 224 + x) * 4; for (let c = 0; c < 3; c++) half[p + c * 256] = LUT[c][rgba[i + c]]; }
      device.queue.writeBuffer(px, 0, half);
    },
    // a model trained further from this one, with only q, k and v changed: its files replace that part of every block
    async attention(dir) {
      const part = dir ? swaps[dir] ??= await Promise.all(own.map(async (_, l) => { const r = await fetch(`${dir}a${String(l).padStart(2, '0')}.bin`); if (!r.ok) throw new Error(dir); return r.arrayBuffer(); })) : own;
      weights.forEach((w, l) => device.queue.writeBuffer(w, O.qw * 8, part[l]));
    },
    // SigLIP 2, pictures: { pool: one unit vector, where: 196 of them, look: what the pooling looks at }
    async sum() { const e = device.createCommandEncoder(), p = e.beginComputePass(); run(p, crown.list); p.end(); device.queue.submit([e.finish()]); const [k, v, ho, hd] = (await Promise.all([crown.hk, crown.hv, crown.ho, crown.hd].map((b) => this.read(b)))).map(floats); H ??= { ask: part('ask', W), o: part('ho', W * W), ob: part('hob', W), nw: part('hnw', W), nb: part('hnb', W), u: part('hu', W * M), ub: part('hub', M), d: part('hd', W * M), db: part('hdb', W) };
      const mix = new Float32Array(W), look = new Float32Array(196); for (let h = 0; h < 12; h++) { const s = new Float32Array(196); let z = 0; for (let j = 0; j < 196; j++) { let a = 0; for (let i = h * 64; i < h * 64 + 64; i++) a += H.ask[i] * k[j * W + i]; s[j] = Math.exp(a / 8); z += s[j]; } for (let j = 0; j < 196; j++) { const w = s[j] / z; look[j] += w / 12; for (let i = h * 64; i < h * 64 + 64; i++) mix[i] += w * v[j * W + i]; } }
      const a = times(H.o, H.ob, mix, W, W); let m = 0, q = 0; for (const x of a) m += x / W; for (const x of a) q += (x - m) ** 2 / W; const n = a.map((x, i) => (x - m) / Math.sqrt(q + 1e-6) * H.nw[i] + H.nb[i]), out = times(H.d, H.db, times(H.u, H.ub, n, W, M).map(tanhGelu), M, W), where = []; for (let j = 0; j < 196; j++) where.push(unit(ho.subarray(j * W, j * W + W).map((x, i) => x + hd[j * W + i]))); return { pool: unit(a.map((x, i) => x + out[i])), where, look }; },
    // SigLIP 2, words: the tokens go in here (64 rows of 768), and come out as one unit vector
    words(rows_) { const pos = part('pos', 64 * W); device.queue.writeBuffer(X[0], 0, rows_.map((x, i) => x + pos[i])); },
    async meaning() { const f = floats(await this.read(fin)).subarray(63 * W, 64 * W); return unit(times(part('hw', W * W), part('hb', W), f, W, W)); }, floats,
    embedPass(pass) { if (isPic) run(pass, [embStep, joinStep]); },
    blockPass(pass, l, whole) { run(pass, whole ? steps[l] : cut[l]?.list ?? steps[l]); },
    // what is switched off in block l: { attn: the whole attention layer, mlp: the whole neuron layer, heads: Set, cells: a function i => true for the neurons that are off }
    async cut(l, off) {
      if (!muteA) { [muteA, muteC, hush, same] = await Promise.all([pipe(MUTE, { C: 192 }), pipe(MUTE, { C: 768 }), pipe(HUSH), drifting()]); }
      const was = cut[l]; if (!off) cut[l] = null; else {
        const h = mask(W, (i) => !off.attn && !off.heads.has(i >> 6)), c = mask(M, (i) => !off.mlp && !off.cells(i)), rest = [...steps[l]], at = (p) => rest.findIndex((s) => s[0] === p), put = (p, ...more) => rest.splice(at(p) + 1, 0, ...more);
        put(P.attn, [muteA, bind(muteA, { 0: h, 1: a }), 3, T], [hush, bind(hush, { 0: h, 1: prob }), Math.ceil(T * T / 64), HEADS]); put(P.up, [muteC, bind(muteC, { 0: c, 1: act }), 12, T]); cut[l] = { list: rest, h, c }; }
      if (was) { was.h.destroy(); was.c.destroy(); }
    },
    get cuts() { return cut.some(Boolean); }, off: (l) => cut[l],       // off: which heads and neurons of block l still speak, or nothing
    // the untouched run is kept, to compare with
    keep(enc) { same.old.forEach((b, l) => enc.copyBufferToBuffer(X[l + 1], 0, b, 0, b.size)); }, driftPass(pass) { run(pass, same.list); }, async drift() { return new Float32Array(await this.read(same.out)); },
    finalPass(pass) { run(pass, [finStep]); },
    async read(b, bytes = b.size, from = 0) { const r = device.createBuffer({ size: bytes, usage: U.MAP_READ | U.COPY_DST }), e = device.createCommandEncoder(); e.copyBufferToBuffer(b, from, r, 0, bytes); device.queue.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); const d = r.getMappedRange().slice(0); r.destroy(); return d; },
  };
}
