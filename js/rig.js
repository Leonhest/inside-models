// Camera for both views: drag turns, right-drag (or shift) moves, wheel or pinch zooms toward the pointer, WASD + QE flies.
import * as THREE from 'three';
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export function createRig(canvas, on) {
  const cam = new THREE.PerspectiveCamera(30, 1, 0.05, 200); cam.coordinateSystem = THREE.WebGPUCoordinateSystem;
  const goal = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, dist: 10 }, now = { ...goal }, keys = new Set(), ptr = new Map();
  const R = new THREE.Vector3(), Up = new THREE.Vector3(), F = new THREE.Vector3(), m = new THREE.Matrix4(); const off = [0, 0]; let part = null, start = null, span = 0, quick = 0;
  const axes = () => { R.setFromMatrixColumn(cam.matrixWorld, 0); Up.setFromMatrixColumn(cam.matrixWorld, 1); F.setFromMatrixColumn(cam.matrixWorld, 2).negate(); };
  const unit = () => 2 * goal.dist * Math.tan(cam.fov * Math.PI / 360) / innerHeight / (part?.k ?? 1);      // world size of a pixel at the target
  const move = (r, u, f = 0) => { axes(); goal.x += R.x * r + Up.x * u + F.x * f; goal.y += R.y * r + Up.y * u + F.y * f; goal.z += R.z * r + Up.z * u + F.z * f; };
  const zoomAt = (k, x, y) => { const d = clamp(goal.dist * k, .6, 60); k = d / goal.dist; const s = unit(); move((x - (part?.x ?? innerWidth / 2 - off[0])) * s * (1 - k), ((part?.y ?? innerHeight / 2 - off[1]) - y) * s * (1 - k)); goal.dist = d; quick = 1; };
  canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); ptr.set(e.pointerId, [e.clientX, e.clientY]); start = { x: e.clientX, y: e.clientY, far: ptr.size > 1, pan: e.button > 0 || e.shiftKey }; span = 0; canvas.focus({ preventScroll: true }); });
  canvas.addEventListener('pointermove', (e) => {
    const p = ptr.get(e.pointerId); if (!p) { on.hover(e.clientX, e.clientY); return; }
    const dx = e.clientX - p[0], dy = e.clientY - p[1]; p[0] = e.clientX; p[1] = e.clientY;
    if (!start.far && Math.hypot(e.clientX - start.x, e.clientY - start.y) < 5) return;
    if (!start.far) { start.far = true; canvas.classList.add('drag'); on.hover(-1, -1); }
    quick = 1; const s = unit();
    if (ptr.size === 2) { const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); move(-dx / 2 * s, dy / 2 * s); if (span) zoomAt(span / d, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); span = d; }
    else if (start.pan) move(-dx * s, dy * s);
    else { const t = 3.2 / innerHeight; goal.yaw += dx * t; goal.pitch = clamp(goal.pitch + dy * t, -1.5, 1.5); }
  });
  const up = (e) => { if (!ptr.delete(e.pointerId)) return; span = 0; canvas.classList.remove('drag'); if (start && !start.far && e.type === 'pointerup') on.click(e.clientX, e.clientY, e); if (ptr.size) start.far = true; };
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up); canvas.addEventListener('pointerleave', () => { if (!ptr.size) on.hover(-1, -1); });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault()); canvas.addEventListener('dblclick', () => on.focus());
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoomAt(Math.exp(clamp(e.deltaY * (e.deltaMode ? 16 : 1), -120, 120) * (e.ctrlKey ? .01 : .0016)), e.clientX, e.clientY); }, { passive: false });
  const typing = (e) => /INPUT|TEXTAREA|SELECT/.test(e.target.tagName) && e.target.type !== 'range';
  addEventListener('keydown', (e) => { if (!e.metaKey && !e.ctrlKey && !e.altKey && !typing(e) && 'wasdqe'.includes(e.key.toLowerCase()) && e.key.length === 1) keys.add(e.key.toLowerCase()); });
  addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase())); addEventListener('blur', () => keys.clear());
  return {
    cam, goal, now, matrix: m, busy: () => ptr.size > 0,
    go(p, instant) {                                                        // take the short way round
      if (p.yaw !== undefined) { const t = 2 * Math.PI; now.yaw -= Math.round((now.yaw - p.yaw) / t) * t; }
      Object.assign(goal, p); quick = 0; if (instant) Object.assign(now, goal);
    },
    // part { k, x, y }: draw the scene k times as large, with its middle at the pixel x, y
    size(w, h, to = null) { part = to; cam.aspect = w / h; if (to) { cam.setViewOffset(w, h, w / 2 - to.x / to.k, h / 2 - to.y / to.k, w / to.k, h / to.k); cam.updateProjectionMatrix(); return; }                                                             // on smaller windows the scene sits a little left and up, clear of the panel
      cam.aspect = w / h; off[0] = w > 820 && w < 2400 ? w * .015 : 0; off[1] = w > 820 && w < 2400 ? h * .04 : 0; cam.setViewOffset(w, h, off[0], off[1], w, h); cam.updateProjectionMatrix();
    },
    update(dt) {
      if (keys.size) { const s = goal.dist * .75 * dt, k = (a, b) => (keys.has(a) ? 1 : 0) - (keys.has(b) ? 1 : 0); move(k('d', 'a') * s, k('e', 'q') * s, k('w', 's') * s); quick = 1; }
      const e = 1 - Math.exp(-dt * (quick ? 14 : 4.5)); for (const k in goal) now[k] += (goal[k] - now[k]) * e;
      cam.position.set(now.x - Math.sin(now.yaw) * Math.cos(now.pitch) * now.dist, now.y + Math.sin(now.pitch) * now.dist, now.z + Math.cos(now.yaw) * Math.cos(now.pitch) * now.dist);
      cam.lookAt(now.x, now.y, now.z); cam.updateMatrixWorld(); m.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); return m.elements;
    },
  };
}
