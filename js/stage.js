// What the model pages share: buttons, the graphics card, the camera row, labels in the scene and the draw loop.
import { Vector3, Vector4 } from './space.js?v=2';
import { createRig } from './rig.js?v=10';
import { resting, still, wake } from './rest.js?v=1';
export const $ = (s) => document.querySelector(s);
export const button = (text, parent, click) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = text; b.onclick = click; parent.append(b); return b; };
export const press = (b, on) => { b.classList.toggle('on', !!on); b.setAttribute('aria-pressed', !!on); };
export const choice = (parent, list, pick) => { const els = {}, set = (k) => { for (const n in els) press(els[n], n === String(k)); }; for (const [k, t] of list) els[k] = button(t, parent, () => { set(k); pick(k); }); return set; };
export const count = (n) => Math.round(n).toLocaleString('en').replace(/,/g, ' ');
export const fatal = (t) => { document.body.classList.add('loading'); $('#msg').textContent = t; }, stop = (t) => { fatal(t); throw new Error(t); };
const PAGES = [['See pictures', [['./', 'DINOv3'], ['siglip.html', 'SigLIP 2'], ['search.html', 'Qwen search'], ['sees.html', 'Qwen'], ['alexnet.html', 'AlexNet'], ['resnet.html', 'ResNet'], ['ijepa.html', 'I-JEPA'], ['video.html', 'V-JEPA 2']]], ['Make pictures', [['cells.html', 'Growing cells'], ['flow.html', 'Flow matching']]]], links = [];
export const nav = () => { const n = $('#pages'), here = location.pathname.split('/').pop() || './'; PAGES.forEach(([name, list], k) => { const b = document.createElement('span'); b.textContent = name; n.append(b); for (const [h, t] of list) { const a = document.createElement('a'); a.href = h; a.textContent = t; if (h === here || (h === './' && here === 'index.html')) a.setAttribute('aria-current', 'page'); n.append(a); if (!k) links.push([a, h]); } }); };
// the tab and the photo go along to the next model, so two models are easy to compare
export const carry = (view, photo) => { const h = `#${view}-${photo}`; for (const [a, base] of links) a.href = base + h; history.replaceState(null, '', h); }, brought = () => { const [view, photo] = location.hash.slice(1).split('-'); return { view: ['network', 'groups', 'shelf'].includes(view) ? view : 'network', photo: ['moon', 'spacewalk', 'earth', 'groceries'].includes(photo) ? photo : null }; };
// a big model waits for a yes, so nobody downloads 2 GB by following a link. On your own computer the files are already there
async function agreed() {
  const said = $('#msg').textContent.match(/([\d.]+) (MB|GB)/), mb = said ? said[1] * (said[2] === 'GB' ? 1000 : 1) : 0, key = 'load ' + location.pathname; let before = null; try { before = sessionStorage.getItem(key); } catch {}
  if (location.hostname === 'localhost' || before || mb <= (innerWidth < 820 || navigator.connection?.saveData ? 20 : 200)) return;
  const text = $('#msg').textContent; $('#msg').textContent = 'This model runs on your own graphics card, so it has to be downloaded first.'; $('#bar').hidden = true;
  await new Promise((go) => { const b = button(`Download ${said[0]}`, $('#load'), go); b.focus(); }); $('#load button').remove(); $('#bar').hidden = false; $('#msg').textContent = text; try { sessionStorage.setItem(key, 1); } catch {}
}
export async function card(limits) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }); if (!adapter) stop('This page needs a browser with WebGPU, such as a recent Chrome.');
  const wants = limits?.(adapter); await agreed(); const device = await adapter.requestDevice(wants); device.onuncapturederror = (e) => console.error('GPU', e.error.message); device.lost.then((i) => { if (i.reason !== 'destroyed') fatal('The graphics card stopped. Reload the page.'); }); return device;
}
// how much room each scene takes, and how far its middle is from the camera's, all in heights of the camera's picture
const SHAPE = { dino: [1.55, .52, -.015, -.04], siglip: [1.64, .66, -.14, 0], ijepa: [1.6, .66, -.08, 0], search: [2.15, .78, .02, -.02], sees: [1.5, .62, -.09, -.05], alexnet: [1.42, .6, -.064, -.03], resnet: [1.35, .68, -.1, .02], clip: [1.2, .854, .2416, -.08], flow: [1.02, .72, .03, 0] }, CLOUD = [.8, .88, 0, -.02];
// the largest free part of the window for a scene of this shape: { k: how large, x, y: where its middle goes }
export function room([w, h, dx, dy], wide, high) {
  const seen = (q) => [...document.querySelectorAll(q)].map((e) => e.getBoundingClientRect()).filter((r) => r.width && r.height), gap = 18, edge = (l, f, k, none) => (l.length ? f(...l.map((r) => r[k])) : none), head = seen('header > :not(h1)'), low = seen('#left > :not(#pick, #resp)'), side = seen('#dock > .side > *'), all = seen('#dock > *'), cards = seen('#dock > :not(.side)');
  const top = edge(seen('#pages'), Math.max, 'bottom', 0) + gap, hx = edge(head, Math.max, 'right', 0) + gap, hy = edge(head, Math.max, 'bottom', 0) + gap, ly = edge(low, Math.min, 'top', high) - gap, lx = edge(seen('#left > :not(#pick) *'), Math.max, 'right', 0) + gap, rx = edge(all, Math.min, 'left', wide) - gap, sy = edge(side, Math.min, 'top', high) - gap, cx = edge(cards, Math.min, 'left', wide) - gap, ry = Math.min(sy, edge(all, Math.min, 'top', high) - gap), W = wide - gap;
  let best = null; for (const [x0, x1, y0, y1] of [[hx, W, top, Math.min(ry, ly)], [hx, cx, top, Math.min(sy, ly)], [hx, rx, top, ly], [gap, rx, hy, ly], [gap, W, hy, Math.min(ry, ly)], [Math.max(hx, lx), rx, top, high - gap], [Math.max(hx, lx), cx, top, sy]]) { const k = Math.min((x1 - x0) / w, (y1 - y0) / h) / high; if (!best || k > best.k) best = { k, x: (x0 + x1) / 2, y: (y0 + y1) / 2 }; }
  best.k = Math.min(1.25, Math.max(.4, best.k)); best.x -= dx * best.k * high; best.y -= dy * best.k * high; return best;
}
// the labels in the scene: one that would land on another of its kind stays away until there is room
export function label(tags, screen) {
  const put = {}; for (const [b, at] of tags) { const q = at(), p = q && screen(...q); let ok = !!p; if (ok && !b.className.includes('name')) { if (b.sized !== b.textContent) { b.sized = b.textContent; b.wide = b.offsetWidth; } const w = b.wide, kind = b.className || (/^\d+$/.test(b.textContent) ? 'n' : 't'), on = put[kind] ??= []; const free = () => !on.some(([x, y, u]) => Math.abs(x - p[0]) < (u + w) / 2 && Math.abs(y - p[1]) < 14); ok = free(); for (let up = 0; !ok && kind.includes('lean') && up < 1; up++) { p[1] -= 15; ok = free(); } if (ok) on.push([p[0], p[1], w]); } b.style.visibility = ok ? 'visible' : 'hidden'; if (ok) b.style.transform = `translate(${p[0].toFixed(1)}px, ${p[1].toFixed(1)}px) translateX(${b.dataset.from ?? '-50%'})`; }
}
export function stage(device, format, { poses, hover, click, focus, depth }) {
  const canvas = $('#gl'), ctx = canvas.getContext('webgpu'), ray = new Vector3(), v4 = new Vector4(), tags = [], shape = Object.entries(SHAPE).find(([k]) => document.body.classList.contains(k))?.[1]; let ms = null, dz = null, was = ''; ctx.configure({ device, format, alphaMode: 'opaque' });
  const s = { canvas, other: null, home: (k = 'angle') => s.rig.go((s.other?.poses ?? poses)(s)[k]), W: 1, H: 1, narrow: false, slow: false, mouse: null, rig: null, wide: () => (s.narrow ? 1.6 : shape ? 1 : Math.max(1, 1.72 / (s.W / s.H))),
    // puts the scene in the largest free part of the window, clear of the text and the panels
    fit() { if (!shape || s.narrow) return s.rig.size(s.W, s.H); s.rig.size(s.W, s.H, room(s.other ? CLOUD : shape, s.W, s.H)); wake(); },
    // where the pointer's line of sight meets the plane x = at: [z, y]
    meet(px, py, at) { const p = s.rig.cam.position; ray.set(px / s.W * 2 - 1, 1 - py / s.H * 2, .5).unproject(s.rig.cam).sub(p); const t = (at - p.x) / ray.x; return t > 0 ? [p.z + ray.z * t, p.y + ray.y * t] : null; },
    screen(x, y, z) { v4.set(x, y, z, 1).applyMatrix4(s.rig.matrix); return v4.w > .2 ? [(v4.x / v4.w + 1) / 2 * s.W, (1 - v4.y / v4.w) / 2 * s.H, v4.w] : null; },
    // whether the pointer or the camera moved since last asked. If not, what is pointed at stays the same, even when the network itself changes
    moved() { const c = s.rig.cam, k = [...(s.mouse ?? [-1, -1]), ...c.matrixWorld.elements, c.projectionMatrix.elements[0]].map((v) => v.toFixed(3)).join(); if (k === was) return false; was = k; return true; },
    tag(text, at, act) { const b = button(text, $('#labels'), act); b.tabIndex = -1; b.disabled = !act; tags.push([b, at]); return b; },
    run(draw, busy = () => false) { s.fit(); document.fonts.ready.then(() => s.fit()); let last = performance.now(); const frame = (now) => { if (resting(s.other ? s.other.busy() : busy())) { last = now; requestAnimationFrame(frame); return; } if (s.slow && still() > 1 && now - last < 160) { requestAnimationFrame(frame); return; } const dt = Math.min((now - last) / 1000, s.slow ? .16 : .05); last = now; const m = s.rig.update(dt), enc = device.createCommandEncoder();
      (s.other?.draw ?? draw)(dt, (color, deep = depth) => enc.beginRenderPass({ colorAttachments: [{ view: ms.createView(), resolveTarget: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'discard', clearValue: color ?? [.0235, .0275, .0314, 1] }], ...(deep ? { depthStencilAttachment: { view: dz.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 1 } } : {}) }), m, s.rig.cam.projectionMatrix.elements, enc);
      device.queue.submit([enc.finish()]); label(tags, s.screen); requestAnimationFrame(frame); }; requestAnimationFrame(frame); } };
  s.rig = createRig(canvas, { hover(x, y) { s.mouse = x < 0 ? null : [x, y]; (s.other ? s.other.hover : hover)?.(s.mouse); }, click: (...a) => (s.other ? s.other.click : click)?.(...a), focus: () => (s.other?.focus ?? focus)() });
  const resize = () => { s.W = innerWidth; s.H = innerHeight; s.narrow = s.W < 820; const d = Math.min(devicePixelRatio, 2, Math.sqrt(5.2e6 / (s.W * s.H))); canvas.width = Math.round(s.W * d); canvas.height = Math.round(s.H * d); const t = (f) => device.createTexture({ size: [canvas.width, canvas.height], format: f, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT }); ms?.destroy(); ms = t(format); dz?.destroy(); dz = t('depth24plus'); s.fit(); };
  addEventListener('resize', resize); resize(); for (const [k, t] of [['angle', 'Reset view'], ['front', 'Front'], ['side', 'Side'], ['top', 'Top']]) button(t, $('#cams'), () => s.home(k)); s.rig.go(poses(s).angle, true); return s;
}
