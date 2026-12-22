// Draws Qwen at work: the photo, 12 walls of patches, each with its neurons, then two walls per language layer: what it looked at or remembered, and its neurons. A wall of attention shows each head on its own: where it looks.
import { EYE, TEXT, SEE, NEURONS, CELLS, isLook } from './vlm.js?v=13';
import { DOT } from './dots.js?v=1';
export const SIZE = 2.6, WALLS = [{ kind: 0, x: 0, n: 1 }]; for (let i = 0; i < EYE; i++) WALLS.push({ kind: 1, layer: i, x: 1 + i * .5, n: 784, side: -1 });
export const EYEN = 3072, WORDY = TEXT * NEURONS + 6 * SEE + 18 * CELLS.memo, LOOKS = WORDY + EYE * EYEN, HEADAT = LOOKS + EYE * 12 * 784, BYTES = HEADAT + 6 * 8 * SEE; for (let i = 0; i < EYE; i++) WALLS.push({ kind: 5, layer: i, x: 1.25 + i * .5, n: EYEN, at: WORDY + i * EYEN, side: 1 }); { let at = TEXT * NEURONS; for (let l = 0; l < TEXT; l++) { const x = 7.3 + l * .54, look = isLook(l), n = look ? SEE : CELLS.memo; WALLS.push({ kind: look ? 3 : 4, layer: l, x, n, at, side: -1 }, { kind: 2, layer: l, x: x + .24, n: NEURONS, at: l * NEURONS, side: 1 }); at += n; } } for (const w of WALLS) Object.assign(w, { a: 1, z: 0, t: 0, home: w.x }, w.kind === 1 && { at: LOOKS + w.layer * 12 * 784, n: 12 * 784 }, w.kind === 3 && { at: HEADAT + (w.layer >> 2) * 8 * SEE, n: 8 * SEE });
// the heads of a wall of attention, four to a row: where cell i of kind 1 (12 heads, 28 x 28) or 3 (8 heads, 14 x 14) lies on the wall, 
const GAP = 1.5, lay = (k) => { const G = k === 1 ? 28 : 14, R = k === 1 ? 3 : 2, e = SIZE / (4 * G + 3 * GAP); return { G, R, e, tall: (R * G + (R - 1) * GAP) * e }; };
export function headSpot(k, i) { const { G, e, tall } = lay(k), h = i / (G * G) | 0, c = i % (G * G); let x = c % G, y = c / G | 0; if (k === 1) { const b = c >> 2; x = (b % 14) * 2 + c % 2; y = (b / 14 | 0) * 2 + (c >> 1) % 2; } return [((h % 4) * (G + GAP) + x + .5) * e - SIZE / 2, tall / 2 - ((h >> 2) * (G + GAP) + y + .5) * e]; }
const CODE = DOT + `struct V { m: mat4x4<f32>, hit: vec4<f32>, sp: vec4<f32>, mouse: vec4<f32> }; struct Wall { x: f32, z: f32, a: f32, t: f32, kind: u32, at: u32, n: u32, p2: u32 };
@group(0) @binding(0) var<uniform> v: V; @group(0) @binding(1) var<storage, read> walls: array<Wall>; @group(0) @binding(2) var<storage, read> now: array<u32>; @group(0) @binding(3) var<storage, read> old: array<u32>;
const Q = array<vec2<f32>, 6>(vec2(-1., -1.), vec2(1., -1.), vec2(-1., 1.), vec2(-1., 1.), vec2(1., -1.), vec2(1., 1.));
fn cell(w: Wall, i: u32) -> f32 { let n = w.at + i; let s = (n % 4) * 8; return mix(f32((old[n / 4] >> s) & 255), f32((now[n / 4] >> s) & 255), w.t) / 255.; }
fn cell1(w: Wall, i: u32) -> f32 { let n = w.at + i; return f32((now[n / 4] >> ((n % 4) * 8)) & 255) / 255.; }
// where dot i lies on its wall
fn spot(w: Wall, i: u32) -> vec2<f32> { let s = ${SIZE};
  if (w.kind == 1) { let hd = i / 784; let cc = i % 784; let b = cc / 4; let x = (b % 14) * 2 + cc % 2; let y = (b / 14) * 2 + (cc / 2) % 2; let e = s / 116.5; return vec2((f32(hd % 4) * 29.5 + f32(x) + .5) * e - s / 2, 43.5 * e - (f32(hd / 4) * 29.5 + f32(y) + .5) * e); }
  if (w.kind == 3) { let hd = i / 196; let cc = i % 196; let e = s / 60.5; return vec2((f32(hd % 4) * 15.5 + f32(cc % 14) + .5) * e - s / 2, 14.75 * e - (f32(hd / 4) * 15.5 + f32(cc / 14) + .5) * e); }
  let e = s / 64.; var top = s / 2; if (w.kind == 2) { top = e * 28.; } if (w.kind == 5) { top = e * 24.; } return vec2((f32(i % 64) + .5) * e - s / 2, top - (f32(i / 64) + .5) * e); }
// its level, as on every other page: 0 quiet, 1 well above usual
fn level(w: Wall, i: u32) -> f32 { var k = 1.5; if (w.kind == 1 || w.kind == 3) { k = 1.15; } if (w.kind == 1 || w.kind == 5) { return cell1(w, i) * k; } return cell(w, i) * k; }
fn shows(w: Wall) -> f32 { if (w.kind == 1 || w.kind == 5) { return w.a * w.t; } return w.a; }
fn mid(w: Wall, g: vec2<f32>) -> vec4<f32> { return v.m * vec4(w.x, g.y, g.x + w.z, 1.); }
struct O { @builtin(position) p: vec4<f32>, @location(0) q: vec2<f32>, @location(1) @interpolate(flat) c: vec3<f32>, @location(2) @interpolate(flat) s: vec2<f32>, @location(3) @interpolate(flat) a: f32 };
// the photo: a picture lying on its wall
@group(0) @binding(4) var tex: texture_2d<f32>; @group(0) @binding(5) var sam: sampler;
@vertex fn photo(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O { let w = walls[ii >> 14]; var o: O; o.q = Q[vi]; let h = ${SIZE / 2}; let p = Q[vi] * h; o.p = v.m * vec4(w.x, p.y, p.x + w.z, 1.); o.a = w.a; return o; }
@fragment fn photoFs(o: O) -> @location(0) vec4<f32> { let t = textureSampleLevel(tex, sam, vec2(o.q.x * .5 + .5, .5 - o.q.y * .5), 0.).rgb; return vec4(t * o.a, o.a); }
`;
// every dot, drawn as on the other pages (js/dots.js): attention blue, neurons gold, memory green
const DOTS = CODE + `@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O { let w = walls[ii >> 14]; let i = ii & 16383; var o: O;
  var hue = 0u; if (w.kind == 2 || w.kind == 5) { hue = 1u; } if (w.kind == 4) { hue = 2u; } var thin = ${(SIZE / 64 * 16).toFixed(4)}; if (w.kind == 1) { thin = ${(SIZE / 116.5 * 16).toFixed(4)}; } if (w.kind == 3) { thin = ${(SIZE / 60.5 * 16).toFixed(4)}; }
  let hit = v.hit.w > 0. && u32(v.hit.x) == ii >> 14 && u32(v.hit.y) == i; let d = dotAt(mid(w, spot(w, i)), Q[vi], level(w, i), hue, thin, shows(w), select(1., 2.3, hit), v.sp.xy, v.sp.zw);
  o.p = d.at; o.q = d.q; o.s = d.s; o.c = select(d.c, vec3(1.), hit); return o; }
@fragment fn fs(o: O) -> @location(0) vec4<f32> { return dotColour(o.q, o.c, o.s); }`;
// the dot under the pointer: the brightest one close to it, as on the other pages. One wall per row of the grid
const PICK = CODE.split('@group(0) @binding(4)')[0] + `@group(0) @binding(4) var<storage, read_write> best: atomic<u32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) { let w = walls[g.y]; if (w.kind == 0 || g.x >= w.n || shows(w) < .3) { return; } let s = dotPull(mid(w, spot(w, g.x)), level(w, g.x), v.mouse.xy, v.sp.zw); if (s > 0.) { atomicMax(&best, (u32(s * 1400.) << 21u) | (g.y << 14u) | g.x); } }`;
// the lines between neurons: white comes in, gold goes out
const LINES = `struct V { m: mat4x4<f32>, px: vec4<f32> }; struct S { a: vec4<f32>, b: vec4<f32> }; @group(0) @binding(0) var<uniform> v: V; @group(0) @binding(1) var<storage, read> ln: array<S>;
struct O { @builtin(position) p: vec4<f32>, @location(0) t: vec2<f32>, @location(1) @interpolate(flat) c: vec3<f32> }; const Q = array<vec2<f32>, 6>(vec2(-1., -1.), vec2(1., -1.), vec2(-1., 1.), vec2(-1., 1.), vec2(1., -1.), vec2(1., 1.));
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> O { var o: O; let s = ln[n]; let q = Q[i]; let a = v.m * vec4(s.a.xyz, 1.); let b = v.m * vec4(s.b.xyz, 1.); if (a.w < .05 || b.w < .05) { o.p = vec4(2., 2., 2., 1.); return o; }
  let d = normalize((b.xy / b.w - a.xy / a.w) / v.px.xy + vec2(1e-5, 0.)); let e = select(a, b, q.x > 0.); o.p = e + vec4(vec2(-d.y, d.x) * q.y * 1.5 * v.px.xy * e.w, 0., 0.); o.t = vec2(q.x * .5 + .5, q.y); o.c = select(vec3(.62, .72, .85), vec3(1., .66, .22), s.b.w > .5) * (.18 + .62 * s.a.w); return o; }
@fragment fn fs(o: O) -> @location(0) vec4<f32> { return vec4(o.c * (.35 + .65 * o.t.x) * (1. - o.t.y * o.t.y), 0.); }`;
export async function createView(device, format) {
  const mk = (n, u) => device.createBuffer({ size: n, usage: u | 8 }), uB = mk(112, 64), wB = mk(WALLS.length * 32, 128), bytes = Math.ceil(BYTES / 4) * 4, now = mk(bytes, 132), old = mk(bytes, 128), tex = device.createTexture({ size: [448, 448], format: 'rgba8unorm', usage: 22 }), over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, add = { srcFactor: 'one', dstFactor: 'one' };
  const mod = (code) => device.createShaderModule({ code }), pm = mod(CODE), dm = mod(DOTS), kinds = await Promise.all([device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: pm, entryPoint: 'photo' }, fragment: { module: pm, entryPoint: 'photoFs', targets: [{ format, blend: { color: over, alpha: over } }] }, multisample: { count: 4 } }), device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: dm, entryPoint: 'vs' }, fragment: { module: dm, entryPoint: 'fs', targets: [{ format, blend: { color: add, alpha: add } }] }, multisample: { count: 4 } })]);
  const bind = (p, list) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: list.map(([binding, r]) => ({ binding, resource: r.createView ? r.createView() : r.label === 'sam' ? r : { buffer: r } })) }), sam = device.createSampler({ label: 'sam', magFilter: 'linear', minFilter: 'linear' });
  const groups = [bind(kinds[0], [[0, uB], [1, wB], [4, tex], [5, sam]]), bind(kinds[1], [[0, uB], [1, wB], [2, now], [3, old]])];
  const pickP = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod(PICK), entryPoint: 'main' } }), bestB = mk(4, 128 | 4), readB = device.createBuffer({ size: 4, usage: 1 | 8 }), pickG = bind(pickP, [[0, uB], [1, wB], [2, now], [3, old], [4, bestB]]);
  const lm = device.createShaderModule({ code: LINES }), lU = mk(80, 64), lB = mk(64 * 32, 128), lp = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: lm }, fragment: { module: lm, targets: [{ format, blend: { color: add, alpha: add } }] }, multisample: { count: 4 } }), lg = device.createBindGroup({ layout: lp.getBindGroupLayout(0), entries: [lU, lB].map((buffer, binding) => ({ binding, resource: { buffer } })) }), lu = new Float32Array(20);
  const uni = new Float32Array(28), data = new ArrayBuffer(WALLS.length * 32), F = new Float32Array(data), I = new Uint32Array(data); let reading = false;
  const view = {
    photo(canvas) { device.queue.copyExternalImageToTexture({ source: canvas }, { texture: tex }, [448, 448]); },
    // the new word's numbers; what was shown before becomes the start of the fade
    load(u8) { const e = device.createCommandEncoder(); e.copyBufferToBuffer(now, 0, old, 0, bytes); device.queue.submit([e.finish()]); device.queue.writeBuffer(now, 0, u8); },
    put(at, u8) { device.queue.writeBuffer(now, at, u8); },
    // links: [from, to, strength, out], places as [x, y, z]
    lines(pass, m, w, h, links) { if (!links.length) return; lu.set(m); lu.set([2 / w, 2 / h], 16); device.queue.writeBuffer(lU, 0, lu); const d = new Float32Array(64 * 8); links.slice(0, 64).forEach(([a, b, s, out], i) => d.set([...a, s, ...b, out], i * 8)); device.queue.writeBuffer(lB, 0, d); pass.setPipeline(lp); pass.setBindGroup(0, lg); pass.draw(6, Math.min(64, links.length)); },
    // aim: where the pointer is, from -1 to 1, to find the dot under it; onPick gets { w, i } or null
    aim: null, onPick: () => {},
    draw(pass, m, cam, hit, w, h) { const camX = cam.position.x, p = cam.projectionMatrix.elements; uni.set(m); uni.set(hit ? [hit.w, hit.i, 0, 1] : [0, 0, 0, 0], 16); uni.set([p[0], p[5], 2 / w, 2 / h, ...(view.aim ?? [9, 9]), 0, 0], 20); device.queue.writeBuffer(uB, 0, uni);
      WALLS.forEach((W, i) => { F.set([W.x, W.z, W.a, W.t], i * 8); I.set([W.kind, W.at ?? 0, W.n], i * 8 + 4); }); device.queue.writeBuffer(wB, 0, data);
      if (view.aim && !reading) { view.aim = null; reading = true; const e = device.createCommandEncoder(); e.clearBuffer(bestB); const c = e.beginComputePass(); c.setPipeline(pickP); c.setBindGroup(0, pickG); c.dispatchWorkgroups(64, WALLS.length); c.end(); e.copyBufferToBuffer(bestB, 0, readB, 0, 4); device.queue.submit([e.finish()]);
        readB.mapAsync(1).then(() => { const b = new Uint32Array(readB.getMappedRange())[0]; readB.unmap(); reading = false; view.onPick(b ? { w: (b >> 14) & 127, i: b & 16383 } : null); }); }
      let at = -1; for (const [W, i] of WALLS.map((W, i) => [W, i]).sort((a, b) => Math.abs(b[0].x - camX) - Math.abs(a[0].x - camX))) if (W.a > .01) { const k = W.kind ? 1 : 0; if (k !== at) { pass.setPipeline(kinds[k]); pass.setBindGroup(0, groups[k]); at = k; } pass.draw(6, W.n, 0, i << 14); } },
  };
  return view;
}
