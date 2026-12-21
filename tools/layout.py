"""3D layout and feature colours for the patches after each block, aligned from block to block.

Positions: UMAP on cosine distance. Worked out from the last block backwards, each block starting from
the next one's layout, so a dot moves because its features changed, not because the map was redrawn.
Colours: the first three principal components of the block's features, rotated to match the next block.
"""
import sys, numpy as np, umap, time
from PIL import Image
from sklearn.decomposition import PCA

D = f".local/{sys.argv[1]}/"; H = np.load(D + "hidden.npy"); L, N, _ = H.shape
# patches of pure black around cut-outs are left out; a second name is a finished layout to turn this one towards
keep = np.asarray(Image.open(D + "photo.png")).reshape(128, 16, 128, 16, 3).max((1, 3, 4)).ravel() > 8 if sys.argv[1].startswith("groceries") else np.ones(N, bool); H = H[:, keep]; n = keep.sum(); print(n, "patches")
near = [np.load(f".local/{sys.argv[2]}/{k}.npy")[:, keep] for k in ("pos", "col")] if len(sys.argv) > 2 else None
def rigid(a, b):                     # rotation (and scale) of a that best matches b, both centred
    u, s, vt = np.linalg.svd(a.T @ b); return u @ vt
pos = np.zeros((L, n, 3), np.float32); col = np.zeros((L, n, 3), np.float32); sv = []
for l in range(L - 1, -1, -1):
    t = time.time()
    X = H[l] / np.linalg.norm(H[l], axis=1, keepdims=True)
    Z = PCA(64, random_state=0).fit_transform(X)
    init = "pca" if l == L - 1 else pos[l + 1] / np.abs(pos[l + 1]).max() * 10
    p = umap.UMAP(n_components=3, n_neighbors=40, min_dist=0.25, metric="euclidean", init=init, random_state=1, n_epochs=250).fit_transform(Z)
    p -= np.median(p, axis=0); p /= np.percentile(np.linalg.norm(p, axis=1), 95)
    c = Z[:, :3] / Z[:, :3].std(axis=0)
    if l == L - 1 and near: p = p @ rigid(p, near[0][l]); c = c @ rigid(c, near[1][l])
    if l < L - 1: p = p @ rigid(p, pos[l + 1]); c = c @ rigid(c, col[l + 1])
    pos[l], col[l] = p, c
    print(l, f"{time.time() - t:.0f}s", flush=True)
full = lambda a: (lambda f: (f.__setitem__((slice(None), keep), a), f)[1])(np.zeros((L, N, 3), np.float32))
np.save(D + "pos.npy", full(pos)); np.save(D + "col.npy", full(col)); np.save(D + "keep.npy", keep)
