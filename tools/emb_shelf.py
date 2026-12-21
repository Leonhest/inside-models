"""Where the 67 photos lie on the search map, from the vectors emb_map.py wrote."""
import json, numpy as np, umap
A = "assets/emb/"; f = np.fromfile(A + "shelf.bin", "<f2").reshape(-1, 2048).astype(np.float32); n = len(f); f /= np.linalg.norm(f, axis=1, keepdims=True); old = json.load(open("assets/sig/shelf.json")); lab = np.array(old["label"]); C = f[:64] @ f[:64].T; np.fill_diagonal(C, -9); o = np.argsort(-C, 1); print("same nearest", (lab[o[:, 0]] == lab).sum(), "of 64; top 7", (lab[o[:, :7]] == lab[:, None]).mean())
p = umap.UMAP(n_neighbors=8, min_dist=.6, spread=1.2, metric="cosine", random_state=3).fit_transform(f); p = (p - p.min(0)) / (p.max(0) - p.min(0)); p = .6 * np.stack([np.argsort(np.argsort(p[:, k])) for k in (0, 1)], 1) / (n - 1) + .4 * p
for _ in range(4000):
    d = p[:, None] - p[None] + 1e-6 * np.sign(np.arange(n)[:, None, None] - np.arange(n)[None, :, None]); a = np.abs(d) + np.eye(n)[..., None] * 9; over = np.clip(.111 - a.max(-1), 0, None); ax = a.argmax(-1)
    if over.max() < .002: break
    push = np.zeros((n, n, 2)); np.put_along_axis(push, ax[..., None], (over * np.sign(np.take_along_axis(d, ax[..., None], 2)[..., 0]))[..., None], 2); p = np.clip(p + push.sum(1) * .25, 0, 1)
print("overlap", over.max()); json.dump({"names": old["names"] + ["Moon", "Spacewalk", "Earth"], "label": old["label"] + [8, 9, 10], "at": p.round(4).tolist()}, open(A + "shelf.json", "w"))
