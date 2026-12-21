"""Draws the ball clips: a ball rolls behind a wall. It comes out again (ball), never comes out (gone), or turns back (back). A tiny ray tracer, 4 x 4 rays a pixel."""
import sys, numpy as np
from PIL import Image
N, AA, F = int(sys.argv[1]) if len(sys.argv) > 1 else 256, 3, 16
def render(bx, seen, wall=True):
    n = N * AA; y, x = np.mgrid[0:n, 0:n]; d = np.stack([(x + .5) / n * 2 - 1, 1 - (y + .5) / n * 2, np.full((n, n), -2.3)], -1); a = .30; d = np.stack([d[..., 0], d[..., 1] * np.cos(a) + d[..., 2] * np.sin(a), d[..., 2] * np.cos(a) - d[..., 1] * np.sin(a)], -1); d /= np.linalg.norm(d, axis=-1, keepdims=True); o = np.array([0, 2.1, 5.6])
    L = np.array([-.45, .8, .5]); L /= np.linalg.norm(L); c = np.array([bx, .42, 0.]); r = .42; lo, hi = np.array([-.55, 0, .6]), np.array([.55, 1.15, .75])
    def ball(o, d):
        if not seen: return np.full(d.shape[:-1], np.inf)
        oc = o - c; b = (oc * d).sum(-1); q = b * b - (oc * oc).sum(-1) + r * r; t = -b - np.sqrt(np.maximum(q, 0)); return np.where((q > 0) & (t > 1e-3), t, np.inf)
    def box(o, d):
        if not wall: return np.full(d.shape[:-1], np.inf)
        i = 1 / np.where(np.abs(d) < 1e-9, 1e-9, d); a, b = (lo - o) * i, (hi - o) * i; n_, f = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1); return np.where((n_ < f) & (n_ > 1e-3), n_, np.inf)
    tf = np.where(d[..., 1] < -1e-4, -o[1] / np.minimum(d[..., 1], -1e-4), np.inf); tb, tw = ball(o, d), box(o, d); t = np.minimum(np.minimum(tf, tb), tw); hit = np.isfinite(t) & (t < 40); p = o + d * np.where(hit, t, 0)[..., None]
    nrm = np.zeros_like(p); nrm[..., 1] = 1; isb, isw = hit & (tb == t), hit & (tw == t); nrm = np.where(isb[..., None], (p - c) / r, nrm); m = np.abs((p - (lo + hi) / 2) / ((hi - lo) / 2)); k = m.argmax(-1); wn = np.eye(3)[k] * np.sign(np.take_along_axis(p - (lo + hi) / 2, k[..., None], -1)); nrm = np.where(isw[..., None], wn, nrm)
    lit = np.maximum((nrm * L).sum(-1), 0); sh = np.zeros_like(lit); rs = np.random.default_rng(0)
    for _ in range(6): l = L + rs.normal(0, .05, 3); l /= np.linalg.norm(l); ld = np.broadcast_to(l, p.shape); sh += (np.isfinite(ball(p + nrm * 2e-3, ld)) | np.isfinite(box(p + nrm * 2e-3, ld))) / 6
    g = np.sin(p[..., 0] * 1.3 + np.sin(p[..., 2] * 9 + 2 * np.sin(p[..., 0] * .7)) * .5) * .5 + np.sin(p[..., 2] * 38 + 3 * np.sin(p[..., 0] * .9)) * .5
    base = np.where(isb[..., None], [.86, .16, .10], np.where(isw[..., None], [.22, .40, .62], np.array([.62, .47, .33]) * np.ones_like(g[..., None]))); col = base * (.30 + .82 * lit * (1 - sh * .85))[..., None]; h = (d * 1 + L); h = L - d; h /= np.linalg.norm(h, axis=-1, keepdims=True); col += (isb * .5 * np.maximum((nrm * h).sum(-1), 0) ** 60)[..., None]
    sky = np.array([.80, .80, .78]) - .10 * (d[..., 1:2] * 2); fog = np.where(hit, 1 - np.exp(-np.maximum(np.where(hit, t, 0) - 6, 0) * .12), 1)[..., None]; col = np.where(hit[..., None], col * (1 - fog) + sky * fog, sky); col = np.clip(col, 0, 1) ** (1 / 1.6); return Image.fromarray((col.reshape(N, AA, N, AA, 3).mean((1, 3)) * 255).astype(np.uint8))
def clip(kind):
    out = []
    for f in range(F): x = -2.4 + 4.8 * f / (F - 1); x, s = (x, True) if kind == "ball" or x < 0 else ((-x, True) if kind == "back" else (x, False)); out.append(render(x, s))
    return out
if __name__ == "__main__":
    for k in ("ball", "gone", "back"):
        c = clip(k); s = Image.new("RGB", (N * 16, N)); [s.paste(i, (j * N, 0)) for j, i in enumerate(c)]; s.save(f".local/vid/{k}{'' if N == 256 else N}.png")
        if N > 256: g = Image.new("RGB", (N * 4, N * 4)); [g.paste(i, (j % 4 * N, j // 4 * N)) for j, i in enumerate(c)]; g.save(f"assets/vid/{k}.jpg", quality=93)
