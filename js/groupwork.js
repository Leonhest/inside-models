// Arranges the dots for Grouping, off the main thread. The same recipe as tools/layout.py: UMAP in three dimensions, from the last block
// backwards, each block starting from the next one's places, or from a guide; the three strongest directions as colours. { level } for every block, then { end }.
const D = 768, A = 1.1422;      // UMAP's curve 1 / (1 + A d²) for min_dist .25; its usual power of 1.06 is left at 1, which looks the same and is far quicker
let N, near, sent, levels = [], basis = null, seed = 1;
const HALF = Float32Array.from({ length: 65536 }, (_, h) => { const e = (h >> 10) & 31, m = h & 1023, g = h & 32768 ? -1 : 1; return e === 0 ? g * m * 2 ** -24 : g * (1 + m / 1024) * 2 ** (e - 15); });
const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed >>> 0; };

// ------------------------------------------------------------ the three strongest directions
function gram(V, n) { for (let a = 0; a < n; a++) { for (let b = 0; b < a; b++) { let q = 0; for (let k = 0; k < D; k++) q += V[a * D + k] * V[b * D + k]; for (let k = 0; k < D; k++) V[a * D + k] -= q * V[b * D + k]; } let q = 1e-20; for (let k = 0; k < D; k++) q += V[a * D + k] ** 2; q = 1 / Math.sqrt(q); for (let k = 0; k < D; k++) V[a * D + k] *= q; } }
function eigen(S, n) { const V = Float64Array.from({ length: n * n }, (_, i) => +(i % (n + 1) === 0)); for (let go = 0; go < 30; go++) for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { const x = S[p * n + q]; if (Math.abs(x) < 1e-14) continue; const th = (S[q * n + q] - S[p * n + p]) / (2 * x), t = (th < 0 ? -1 : 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c; for (let k = 0; k < n; k++) { const a = S[k * n + p], b = S[k * n + q]; S[k * n + p] = c * a - s * b; S[k * n + q] = s * a + c * b; } for (let k = 0; k < n; k++) { const a = S[p * n + k], b = S[q * n + k]; S[p * n + k] = c * a - s * b; S[q * n + k] = s * a + c * b; const u = V[k * n + p], v = V[k * n + q]; V[k * n + p] = c * u - s * v; V[k * n + q] = s * u + c * v; } } return [Array.from({ length: n }, (_, i) => i).sort((a, b) => S[b * n + b] - S[a * n + a]), V]; }
function strongest(X) {
  const Q = 8, mean = new Float32Array(D); for (let i = 0; i < N; i++) for (let k = 0; k < D; k++) mean[k] += X[i * D + k] / N;
  const V = new Float64Array(Q * D); for (let k = 0; k < V.length; k++) V[k] = (basis ? basis[k] : 0) + (rnd() / 2 ** 32 - .5) * (basis ? .02 : 1); gram(V, Q);
  const rows = []; for (let i = 0; i < N; i += 3) rows.push(i); const Y = new Float64Array(Q);
  for (let go = 0; go < (basis ? 6 : 14); go++) { const Z = new Float64Array(Q * D); for (const i of rows) { const o = i * D; for (let a = 0; a < Q; a++) { let q = 0; const v = a * D; for (let k = 0; k < D; k++) q += (X[o + k] - mean[k]) * V[v + k]; Y[a] = q; } for (let a = 0; a < Q; a++) { const q = Y[a], v = a * D; for (let k = 0; k < D; k++) Z[v + k] += q * (X[o + k] - mean[k]); } } V.set(Z); gram(V, Q); }
  basis = V; const P = new Float64Array(N * Q), S = new Float64Array(Q * Q); for (let i = 0; i < N; i++) for (let a = 0; a < Q; a++) { let q = 0; for (let k = 0; k < D; k++) q += (X[i * D + k] - mean[k]) * V[a * D + k]; P[i * Q + a] = q; } for (let i = 0; i < N; i++) for (let a = 0; a < Q; a++) for (let b = 0; b < Q; b++) S[a * Q + b] += P[i * Q + a] * P[i * Q + b] / N;
  const [best, R] = eigen(S, Q), Z = new Float32Array(N * 3); for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) { let q = 0; for (let a = 0; a < Q; a++) q += P[i * Q + a] * R[a * Q + best[c]]; Z[i * 3 + c] = q; } return Z;
}

// ------------------------------------------------------------ UMAP
function links(list) {
  const goal = Math.log2(near + 1), to = new Int32Array(N * near), w = new Float32Array(N * near), d = new Float32Array(near);
  for (let i = 0; i < N; i++) { for (let k = 0; k < near; k++) { to[i * near + k] = list[(i * near + k) * 2]; d[k] = Math.sqrt(Math.max(0, 2 - 2 * list[(i * near + k) * 2 + 1])); } const r = d[0]; let lo = 0, hi = Infinity, s = 1; for (let go = 0; go < 64; go++) { let q = 0; for (let k = 0; k < near; k++) q += d[k] > r ? Math.exp(-(d[k] - r) / s) : 1; if (Math.abs(q - goal) < 1e-4) break; if (q > goal) { hi = s; s = (lo + hi) / 2; } else { lo = s; s = hi === Infinity ? s * 2 : (lo + hi) / 2; } } s = Math.max(s, 1e-4); for (let k = 0; k < near; k++) w[i * near + k] = d[k] > r ? Math.exp(-(d[k] - r) / s) : 1; }
  const at = new Int32Array(N + 1); for (const j of to) at[j + 1]++; for (let i = 0; i < N; i++) at[i + 1] += at[i]; const from = new Int32Array(N * near), back = new Float32Array(N * near), fill = at.slice(); for (let i = 0; i < N; i++) for (let k = i * near; k < (i + 1) * near; k++) { const e = fill[to[k]]++; from[e] = i; back[e] = w[k]; }
  const a = [], b = [], v = [], seen = new Float32Array(N); for (let i = 0; i < N; i++) { for (let k = i * near; k < (i + 1) * near; k++) seen[to[k]] = w[k]; for (let e = at[i]; e < at[i + 1]; e++) { const j = from[e], q = seen[j], p = q + back[e] - q * back[e]; a.push(i); b.push(j); v.push(p); if (q) seen[j] = -1; } for (let k = i * near; k < (i + 1) * near; k++) { if (seen[to[k]] > 0) { a.push(i); b.push(to[k]); v.push(w[k]); } seen[to[k]] = 0; } }
  return [Int32Array.from(a), Int32Array.from(b), Float32Array.from(v)];
}
function arrange([a, b, v], start, EPOCHS, speed = 1, size = 0) {      // size: how large the start really is; 0: any shape, made to fit
  const p = new Float32Array(N * 3); for (let c = 0; c < 3; c++) { let lo = Infinity, hi = -Infinity; for (let i = 0; i < N; i++) { const x = start[i * 3 + c]; lo = Math.min(lo, x); hi = Math.max(hi, x); } for (let i = 0; i < N; i++) p[i * 3 + c] = (size ? size * start[i * 3 + c] : 10 * (start[i * 3 + c] - lo) / (hi - lo || 1)) + (rnd() / 2 ** 32 - .5) * 1e-3; }
  let top = 0; for (const x of v) top = Math.max(top, x); const E = v.length, every = Float32Array.from(v, (x) => top / x), next = every.slice(), away = Float32Array.from(every, (x) => x / 5), nextAway = away.slice(), clip = (x) => (x > 4 ? 4 : x < -4 ? -4 : x);
  for (let n = 0; n < EPOCHS; n++) { const rate = speed * (1 - n / EPOCHS); for (let e = 0; e < E; e++) { if (next[e] > n) continue; const i = a[e] * 3, j = b[e] * 3; let x = p[i] - p[j], y = p[i + 1] - p[j + 1], z = p[i + 2] - p[j + 2], q = x * x + y * y + z * z;
    if (q > 0) { const k = -2 * A / (A * q + 1); x = clip(x * k) * rate; y = clip(y * k) * rate; z = clip(z * k) * rate; p[i] += x; p[i + 1] += y; p[i + 2] += z; p[j] -= x; p[j + 1] -= y; p[j + 2] -= z; } next[e] += every[e];
    const m = ((n - nextAway[e]) / away[e]) | 0; for (let r = 0; r < m; r++) { const g = (rnd() % N) * 3; if (g === i) continue; x = p[i] - p[g]; y = p[i + 1] - p[g + 1]; z = p[i + 2] - p[g + 2]; q = x * x + y * y + z * z; const k = 2 / ((.001 + q) * (1 + A * q)); p[i] += clip(x * k) * rate; p[i + 1] += clip(y * k) * rate; p[i + 2] += clip(z * k) * rate; } nextAway[e] += m * away[e]; } }
  for (let c = 0; c < 3; c++) { const s = new Float32Array(N); for (let i = 0; i < N; i++) s[i] = p[i * 3 + c]; s.sort(); const m = (s[(N - 1) >> 1] + s[N >> 1]) / 2; for (let i = 0; i < N; i++) p[i * 3 + c] -= m; } const r = new Float32Array(N); for (let i = 0; i < N; i++) r[i] = Math.hypot(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]); r.sort(); const k = 1 / r[N * .95 | 0]; for (let i = 0; i < N * 3; i++) p[i] *= k; return [p, 1 / k];
}
// turned (or mirrored) as a whole so that it lies as close as possible to another
function turned(p, to) {
  let m = new Float64Array(9), s = 0; for (let i = 0; i < N; i++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) m[a * 3 + b] += p[i * 3 + a] * to[i * 3 + b]; for (const x of m) s = Math.max(s, Math.abs(x)); if (!s) return p; m = m.map((x, i) => x / s + (i % 4 === 0 ? 1e-7 : 0));
  for (let go = 0; go < 60; go++) { const c = (a, b) => m[(a + 1) % 3 * 3 + (b + 1) % 3] * m[(a + 2) % 3 * 3 + (b + 2) % 3] - m[(a + 1) % 3 * 3 + (b + 2) % 3] * m[(a + 2) % 3 * 3 + (b + 1) % 3], det = m[0] * c(0, 0) + m[1] * c(0, 1) + m[2] * c(0, 2); if (!det) return p; m = Float64Array.from(m, (x, i) => (x + c((i / 3) | 0, i % 3) / det) / 2); }
  const o = new Float32Array(N * 3); for (let i = 0; i < N; i++) for (let b = 0; b < 3; b++) o[i * 3 + b] = p[i * 3] * m[b] + p[i * 3 + 1] * m[3 + b] + p[i * 3 + 2] * m[6 + b]; return o;
}

// there: which dots there are. N counts those only; what goes back has a row for all
let ALL, list; const pick = (a, n, w) => { const o = new Float32Array(n * N * w); for (let l = 0; l < n; l++) for (let k = 0; k < N; k++) for (let c = 0; c < w; c++) o[(l * N + k) * w + c] = a[(l * ALL + list[k]) * w + c]; return o; }, spread = (a, n) => { const o = new Float32Array(n * ALL * 3); for (let l = 0; l < n; l++) for (let k = 0; k < N; k++) for (let c = 0; c < 3; c++) o[(l * ALL + list[k]) * 3 + c] = a[(l * N + k) * 3 + c]; return o; };
onmessage = ({ data: m }) => {
  if (m.start) { near = m.start.near; sent = m.start.sent; ALL = m.start.there.length; list = []; m.start.there.forEach((v, i) => { if (v) list.push(i); }); N = list.length; levels = []; basis = null; seed = 1; return; }
  if (m.level !== undefined) {
    const all = Float32Array.from(new Uint16Array(m.unit), (h) => HALF[h]), most = new Float32Array(D); for (let i = 0; i < ALL; i++) for (let k = 0; k < D; k++) { const v = Math.abs(all[i * D + k]); if (v > most[k]) most[k] = v; }
    const f = new Int8Array(ALL * D), s = most.map((v) => Math.max(v / 127, 1e-9)); for (let i = 0; i < ALL; i++) for (let k = 0; k < D; k++) f[i * D + k] = Math.round(all[i * D + k] / s[k]);
    let X = all, by = new Float32Array(ALL * near * 2); for (let i = 0; i < ALL; i++) by.set(m.near.subarray(i * sent * 2, (i * sent + near) * 2), i * near * 2); if (N < ALL) { X = pick(all, 1, D); by = pick(by, 1, near * 2); const to = new Int32Array(ALL).fill(-1); list.forEach((i, k) => { to[i] = k; }); for (let e = 0; e < by.length; e += 2) by[e] = Math.max(0, to[by[e]]); }
    levels[m.level] = { f, scale: s.map((v) => v * v), Z: strongest(X), links: links(by) }; return;
  }
  // guide: { pos, col, size } after every block, from another run on the same photo. Each block starts from its places there, so what moves is what the model sees differently
  const L = levels.length, guide = m.end.guide && { pos: pick(m.end.guide.pos, L, 3), col: pick(m.end.guide.col, L, 3) }, pos = new Float32Array(L * N * 3), col = new Float32Array(L * N * 3); const size = []; let p = null, c = null;
  for (let l = L - 1; l >= 0; l--) { const { Z, links } = levels[l], part = (a) => a.subarray(l * N * 3, (l + 1) * N * 3), like = guide && { pos: part(guide.pos), col: part(guide.col) }, [q, r] = arrange(links, like?.pos ?? p ?? Z, like || p ? 70 : 250, like ? .1 : 1, like ? m.end.guide.size[l] : 0), z = new Float32Array(N * 3); for (let k = 0; k < 3; k++) { let s = 1e-12; for (let i = 0; i < N; i++) s += Z[i * 3 + k] ** 2 / N; s = 1 / Math.sqrt(s); for (let i = 0; i < N; i++) z[i * 3 + k] = Z[i * 3 + k] * s; }
    p = like || p ? turned(q, like?.pos ?? p) : q; c = like || c ? turned(z, like?.col ?? c) : z; size[l] = r; pos.set(p, l * N * 3); col.set(c, l * N * 3); postMessage({ left: l }); }
  const feats = levels.map((v) => v.f), scale2 = levels.map((v) => v.scale); levels = []; postMessage({ done: { pos: spread(pos, L), col: spread(col, L), feats, scale2, size } }, feats.map((f) => f.buffer));
};
