// The little camera maths the pages need: points, 4 x 4 matrices (column by column) and a camera with perspective.
const inverse = (m) => {
  const o = new Array(16), [a, b, c, d, e, f, g, h, i, j, k, l, n, p, q, r] = m;
  const s0 = a * f - e * b, s1 = a * g - e * c, s2 = a * h - e * d, s3 = b * g - f * c, s4 = b * h - f * d, s5 = c * h - g * d, c5 = k * r - q * l, c4 = j * r - p * l, c3 = j * q - p * k, c2 = i * r - n * l, c1 = i * q - n * k, c0 = i * p - n * j, t = 1 / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0);
  o[0] = (f * c5 - g * c4 + h * c3) * t; o[1] = (-b * c5 + c * c4 - d * c3) * t; o[2] = (p * s5 - q * s4 + r * s3) * t; o[3] = (-j * s5 + k * s4 - l * s3) * t;
  o[4] = (-e * c5 + g * c2 - h * c1) * t; o[5] = (a * c5 - c * c2 + d * c1) * t; o[6] = (-n * s5 + q * s2 - r * s1) * t; o[7] = (i * s5 - k * s2 + l * s1) * t;
  o[8] = (e * c4 - f * c2 + h * c0) * t; o[9] = (-a * c4 + b * c2 - d * c0) * t; o[10] = (n * s4 - p * s2 + r * s0) * t; o[11] = (-i * s4 + j * s2 - l * s0) * t;
  o[12] = (-e * c3 + f * c1 - g * c0) * t; o[13] = (a * c3 - b * c1 + c * c0) * t; o[14] = (-n * s3 + p * s1 - q * s0) * t; o[15] = (i * s3 - j * s1 + k * s0) * t; return o;
};
export class Matrix4 {
  elements = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  multiplyMatrices({ elements: a }, { elements: b }) { const o = this.elements; for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return this; }
}
export class Vector4 {
  set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
  applyMatrix4({ elements: e }) { const { x, y, z, w } = this; return this.set(e[0] * x + e[4] * y + e[8] * z + e[12] * w, e[1] * x + e[5] * y + e[9] * z + e[13] * w, e[2] * x + e[6] * y + e[10] * z + e[14] * w, e[3] * x + e[7] * y + e[11] * z + e[15] * w); }
}
export class Vector3 {
  x = 0; y = 0; z = 0;
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  sub(v) { return this.set(this.x - v.x, this.y - v.y, this.z - v.z); }
  negate() { return this.set(-this.x, -this.y, -this.z); }
  setFromMatrixColumn({ elements: e }, c) { return this.set(e[c * 4], e[c * 4 + 1], e[c * 4 + 2]); }
  // from a place on the screen (-1 to 1, and depth 0 to 1) back into the scene
  unproject(cam) { const v = new Vector4().set(this.x, this.y, this.z, 1).applyMatrix4({ elements: inverse(cam.projectionMatrix.elements) }).applyMatrix4(cam.matrixWorld); return this.set(v.x / v.w, v.y / v.w, v.z / v.w); }
}
export class Camera {
  aspect = 1; view = null; position = new Vector3(); projectionMatrix = new Matrix4(); matrixWorld = new Matrix4(); matrixWorldInverse = new Matrix4();
  constructor(fov, near, far) { this.fov = fov; this.near = near; this.far = far; }
  // show only a part of a larger picture: its size, then the corner and size of the part
  setViewOffset(fw, fh, x, y, w, h) { this.aspect = fw / fh; this.view = [fw, fh, x, y, w, h]; }
  updateProjectionMatrix() {
    const { near: n, far: f, view: v } = this; let top = n * Math.tan(this.fov * Math.PI / 360), h = 2 * top, w = this.aspect * h, left = -w / 2; if (v) { left += v[2] * w / v[0]; top -= v[3] * h / v[1]; w *= v[4] / v[0]; h *= v[5] / v[1]; }
    const right = left + w, low = top - h; this.projectionMatrix.elements = [2 * n / w, 0, 0, 0, 0, 2 * n / h, 0, 0, (right + left) / w, (top + low) / h, -f / (f - n), -1, 0, 0, -f * n / (f - n), 0];
  }
  lookAt(x, y, z) {
    const p = this.position; let bx = p.x - x, by = p.y - y, bz = p.z - z, l = Math.hypot(bx, by, bz) || 1; bx /= l; by /= l; bz /= l; let rx = bz, rz = -bx; l = Math.hypot(rx, rz); if (l < 1e-6) { rx = 1; rz = 0; l = 1; } rx /= l; rz /= l;
    const ux = by * rz, uy = bz * rx - bx * rz, uz = -by * rx; this.matrixWorld.elements = [rx, 0, rz, 0, ux, uy, uz, 0, bx, by, bz, 0, p.x, p.y, p.z, 1];
  }
  updateMatrixWorld() { this.matrixWorldInverse.elements = inverse(this.matrixWorld.elements); }
}
