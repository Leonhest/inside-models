// The grouping view, for any model. 16 384 dots = the 128 x 128 patches of a 2048 px photo; places, colours and likeness come
// from the model's features after each block, worked out beforehand (see tools/) or live (livegroups.js, with fewer patches).
import { dated } from './dated.js?v=1';
const MOST = 16384, SP = 0.034 * 128, SC = 2.75;
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), smooth = (v) => { v = clamp(v); return v * v * (3 - 2 * v); };
export function createGroups(device, format) {
  const U = GPUBufferUsage, mk = (n, u = U.STORAGE) => device.createBuffer({ size: n, usage: u | U.COPY_DST });
  const P = new Float32Array(MOST * 4), C = new Float32Array(MOST * 4), uni = new Float32Array(24), pB = mk(P.byteLength), cB = mk(C.byteLength), uB = mk(96, U.UNIFORM);
  const module = device.createShaderModule({ code: `struct V { m: mat4x4<f32>, scale: vec2<f32>, px: vec2<f32>, mid: f32, depth: f32, pick: f32, pad: f32 };
@group(0) @binding(0) var<uniform> v: V; @group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>; @group(0) @binding(2) var<storage, read> col: array<vec4<f32>>;
const Q = array<vec2<f32>, 6>(vec2(-1., -1.), vec2(1., -1.), vec2(-1., 1.), vec2(-1., 1.), vec2(1., -1.), vec2(1., 1.));
struct O { @builtin(position) p: vec4<f32>, @location(0) q: vec2<f32>, @location(1) @interpolate(flat) c: vec3<f32>, @location(2) @interpolate(flat) r: f32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> O { var o: O; let w = pos[n]; if (w.w < .002) { o.p = vec4(2., 2., 2., 1.); return o; }
  o.p = v.m * vec4(w.xyz, 1.); var s = w.w * .5; if (f32(n) == v.pick) { s *= 2.; } let half_ = max(s * v.scale, .8 * v.px * o.p.w); o.p += vec4(Q[i] * half_, 0., 0.); o.q = Q[i]; o.r = half_.y / o.p.w / v.px.y;
  o.c = col[n].rgb * mix(1., clamp(1. + (v.mid - o.p.w) * .25, .3, 1.35), v.depth); if (f32(n) == v.pick) { o.c = vec3(1.); } return o; }
@fragment fn fs(o: O) -> @location(0) vec4<f32> { let r = length(o.q); let a = 1. - smoothstep(1. - 1. / max(o.r, 1.), 1., r); if (a < .35) { discard; }
  return vec4(pow(clamp(o.c * (1. - .28 * r * r), vec3(0.), vec3(1.)), vec3(1. / 2.2)) * a, a); }` });
  const b = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, pipe = device.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format, blend: { color: b, alpha: b } }] }, primitive: { topology: 'triangle-list' }, depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal' }, multisample: { count: 4 } });
  const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [uB, pB, cB].map((buffer, binding) => ({ binding, resource: { buffer } })) });

  const sets = {}, delay = Float32Array.from({ length: MOST }, (_, i) => ((i * 0.61803398875) % 1) * 0.45);
  async function load(name) {     // name: a folder in assets/
    if (sets[name]) return sets[name]; const N = MOST, get = async (f) => { const r = await fetch(dated(`assets/${name}/${f}`)); if (!r.ok) throw new Error(f); return r; };
    const [pos, col, meta] = await Promise.all([get('pos.bin').then((r) => r.arrayBuffer()), get('col.bin').then((r) => r.arrayBuffer()), get('meta.json').then((r) => r.json())]), blocks = meta.blocks ?? 12, feats = new Array(blocks + 1), set = sets[name] = build({ G: 128, pos: new Int16Array(pos), unit: 3 / 32767, col: new Uint8Array(col), meta, feats });
    (async () => { for (let l = blocks; l >= 0; l--) { feats[l] = new Int8Array(await (await get(`f${String(l).padStart(2, '0')}.bin`)).arrayBuffer()); g.want = null; } })().catch((e) => console.error(e));
    return set;
  }
  // pos: every dot after every block, times unit; col: the photo's pixels, then the colours after every block; feats: whole numbers, D for each patch, scale2 their squared sizes
  function build(raw) {
    const { G, pos: p16, unit, col: c8, meta, feats } = raw, N = G * G, blocks = meta.blocks ?? 12, STAGES = blocks + 2, live = []; for (let i = 0; i < N; i++) if (!meta.empty || c8[i * 3] + c8[i * 3 + 1] + c8[i * 3 + 2]) live.push(i);      // empty background is left out
    const n = live.length, there = new Uint8Array(N); for (const i of live) there[i] = 1; const where = new Float32Array(STAGES * N * 3), tint = new Float32Array(STAGES * N * 3);
    for (let i = 0; i < N; i++) { where[i * 3] = ((i % G) - (G - 1) / 2) * SP / G; where[i * 3 + 1] = ((G - 1) / 2 - ((i / G) | 0)) * SP / G; }
    for (let l = 0; l < STAGES - 1; l++) {                                  // each block's cloud is centred and scaled as a whole to fit the view
      const o = l * N * 3, mid = [0, 0, 0]; let tall = 0;
      for (let c = 0; c < 3; c++) { const v = p16.constructor.from(live, (i) => p16[o + i * 3 + c]).sort(), a = v[n * .002 | 0], z = v[n * .998 | 0]; mid[c] = (a + z) / 2; if (c === 1) tall = (z - a) / 2 * unit; }
      const far = Float32Array.from(live, (i) => Math.hypot(p16[o + i * 3] - mid[0], p16[o + i * 3 + 1] - mid[1], p16[o + i * 3 + 2] - mid[2]) * unit);
      far.sort(); const k = Math.min(SC, 2.1 / tall, 2.75 / far[n * .995 | 0]) * unit; for (let i = 0; i < N * 3; i++) where[N * 3 + o + i] = (p16[o + i] - mid[i % 3]) * k;
    }
    for (let k = 0; k < tint.length; k++) tint[k] = Math.pow(c8[k] / 255, 2.2);
    for (let i = 0; i < N; i++) {                                           // feature colour gives the hue, the photo's light and shade gives the texture
      const v = .42 + .95 * Math.pow(clamp(.2126 * tint[i * 3] + .7152 * tint[i * 3 + 1] + .0722 * tint[i * 3 + 2]), .45);
      for (let s = 1; s < STAGES; s++) { const o = (s * N + i) * 3, g = .3 * tint[o] + .6 * tint[o + 1] + .1 * tint[o + 2]; for (let c = 0; c < 3; c++) tint[o + c] = (g + (tint[o + c] - g) * .82) * v; }
    }
    for (let k = 0; k < N * 3; k++) tint[k] = tint[k] * 1.7 + (k % 3 === 2 ? .02 : .012);
    return { raw, G, N, D: meta.scale2[0].length, where, tint, meta, live, there, blocks, feats };
  }
  const like = new Float32Array(MOST), lit = new Float32Array(MOST), sims = new Float32Array(MOST); let focus = 0, drawn = -1, busy = true, hide = 0;
  const g = {
    set: null, stage: 0, goal: 0, pick: -1, box: null, only: false, alike: .45, want: null, like, onLike: () => {},
    load, build, put(s) { g.set = s; busy = true; g.want = null; lit.fill(0); }, get side() { return g.set?.G ?? 128; },
    block: () => (g.stage < .5 ? g.set.blocks : Math.round(g.stage) - 1),             // on the photo, the likeness of the last block
    similar() {
      const { N, G, D } = g.set, l = g.block(), key = [l, g.pick, g.box, g.alike].join(); if (g.want === key) return;
      if (g.box) { const [x0, y0, x1, y1] = g.box; for (let i = 0; i < N; i++) { const x = i % G, y = (i / G) | 0; like[i] = g.set.there[i] && x >= x0 && x <= x1 && y >= y0 && y <= y1 ? 1 : 0; } }
      else {
        const f = g.set.feats[l]; if (!f) return; const s2 = g.set.meta.scale2[l], q = new Float32Array(D); for (let d = 0; d < D; d++) q[d] = f[g.pick * D + d] * s2[d];
        for (let i = 0, o = 0; i < N; i++, o += D) { let s = 0; for (let d = 0; d < D; d++) s += f[o + d] * q[d]; sims[i] = s; }
        const { live, there } = g.set, n = live.length, sorted = Float32Array.from(live, (i) => sims[i]).sort(), lo = sorted[n * (.25 + .735 * g.alike) | 0], hi = Math.max(lo + 1e-3, sorted[n * .995 | 0]);     // the slider moves where "alike" begins
        for (let i = 0; i < N; i++) like[i] = i === g.pick ? 1 : !there[i] ? 0 : smooth((sims[i] - lo) / (hi - lo));
      }
      g.want = key; g.onLike(like);
    },
    centre() { let x = 0, y = 0, z = 0, w = 0; if (g.pick < 0 && !g.box) return null; const { N } = g.set; for (let i = 0; i < N; i++) { const k = like[i] > .5 ? like[i] : 0; x += P[i * 4] * k; y += P[i * 4 + 1] * k; z += P[i * 4 + 2] * k; w += k; } if (!w) return null; x /= w; y /= w; z /= w; let r = 0; for (let i = 0; i < N; i++) if (like[i] > .5) r += Math.hypot(P[i * 4] - x, P[i * 4 + 1] - y, P[i * 4 + 2] - z); return { x, y, z, dist: clamp(r / w * 7, 1.6, 11) }; },
    nearest(e, mx, my, w, h, dist) {
      const { N } = g.set; let best = -1, bs = 260; for (let i = 0; i < N; i++) { if (P[i * 4 + 3] < .002) continue; const x = P[i * 4], y = P[i * 4 + 1], z = P[i * 4 + 2], q = e[3] * x + e[7] * y + e[11] * z + e[15]; if (q < .05) continue;
        const px = ((e[0] * x + e[4] * y + e[8] * z + e[12]) / q + 1) * w / 2 - mx, py = (1 - (e[1] * x + e[5] * y + e[9] * z + e[13]) / q) * h / 2 - my, d = px * px + py * py, s = d + (q - dist) * 22; if (d < 260 && s < bs) { bs = s; best = i; } } return best;      // prefers the front of the cloud
    },
    draw(pass, m, proj, w, h, dt, dist) {
      if (!g.set) return; const { N } = g.set; g.stage += (g.goal - g.stage) * (1 - Math.exp(-dt * 7)); if (Math.abs(g.goal - g.stage) < 5e-4) g.stage = g.goal;
      const chosen = g.pick >= 0 || g.box; if (chosen) g.similar(); const on = chosen && g.want ? 1 : 0, e = 1 - Math.exp(-dt * 10); let moving = Math.abs(on - focus) > .002; focus = moving ? focus + (on - focus) * e : on;
      const hg = g.only && on ? 1 : 0; if (Math.abs(hg - hide) > .002) { hide += (hg - hide) * e; moving = true; } else hide = hg;
      if (on) for (let i = 0; i < N; i++) { const d = like[i] - lit[i]; if (d > .004 || d < -.004) { lit[i] += d * e; moving = true; } }
      if (moving || busy || drawn !== g.stage) { place(); drawn = g.stage; busy = moving; device.queue.writeBuffer(pB, 0, P, 0, N * 4); device.queue.writeBuffer(cB, 0, C, 0, N * 4); }
      uni.set(m, 0); uni.set([proj[0], proj[5], 2 / w, 2 / h, dist, smooth(g.stage), g.box ? -1 : g.pick, 0], 16); device.queue.writeBuffer(uB, 0, uni); pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(6, N);
    },
  };
  const HOT = [.9, .55, .1];
  function place() {
    const { where, tint, there, N, G } = g.set, big = 128 / G, cloud = .031 * Math.pow(big, .62), STAGES = g.set.blocks + 2, a = Math.min(STAGES - 2, Math.floor(g.stage)), f = g.stage - a, o1 = a * N * 3, o2 = o1 + N * 3, o0 = a > 1 ? o1 - N * 3 : o1, o3 = a < STAGES - 2 ? o2 + N * 3 : o2, dim = 1 - focus * .93, flat = big > 1 ? .033 * big : .039, base = a === 0 ? flat + (cloud - flat) * f : cloud;
    for (let i = 0; i < N; i++) {
      const t = a === 0 ? smooth((f - delay[i]) / .55) : f, t2 = t * t, t3 = t2 * t;           // a curve through the blocks, so a dot does not stop at each one
      const w0 = a ? (-t3 + 2 * t2 - t) / 2 : 0, w1 = a ? (3 * t3 - 5 * t2 + 2) / 2 : 1 - t, w2 = a ? (-3 * t3 + 4 * t2 + t) / 2 : t, w3 = a ? (t3 - t2) / 2 : 0, l = lit[i], d = dim + focus * .93 * l, hot = focus * l * l * (g.only ? .12 : .5);
      for (let c = 0; c < 3; c++) { const k = i * 3 + c, j = i * 4 + c; P[j] = where[o0 + k] * w0 + where[o1 + k] * w1 + where[o2 + k] * w2 + where[o3 + k] * w3; C[j] = (tint[o1 + k] + (tint[o2 + k] - tint[o1 + k]) * t) * d + HOT[c] * hot; }
      P[i * 4 + 3] = !there[i] ? 0 : base * (1 + focus * (l * .55 - .12)) * (1 - hide * (1 - clamp((l - .12) * 4)));
    }
  }
  return g;
}
