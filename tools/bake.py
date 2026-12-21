"""Pack the layouts, colours and features into small files for the page.

pos.bin    int16  [13][16384][3]   position / 32767 * 3
col.bin    uint8  [14][16384][3]   stage 0 = the photo itself, then feature colours per block
f00..f12   int8   [16384][64]      unit feature vectors in their 64 strongest directions, so a dot
                                   product is the cosine similarity of the full 768-number vectors
"""
import json, os, sys, numpy as np
from PIL import Image
name = sys.argv[1]; D = f".local/{name}/"; H = np.load(D + "hidden.npy"); pos = np.load(D + "pos.npy"); col = np.load(D + "col.npy")
L, N, _ = H.shape; rs = np.random.default_rng(0); A = f"assets/{name}/"; os.makedirs(A, exist_ok=True)
photo = Image.open(D + "photo.png")
photo.save(A + "photo.jpg", quality=88)
px = np.asarray(photo.resize((128, 128), Image.BOX)).reshape(-1, 3)
(np.clip(pos / 3, -1, 1) * 32767).round().astype("<i2").tofile(A + "pos.bin")
keep = np.load(D + "keep.npy") if os.path.exists(D + "keep.npy") else np.ones(N, bool); px = np.where(keep[:, None], np.maximum(px, 1 if not keep.all() else 0), 0)      # empty patches are exactly black
fc = np.clip(0.5 + col * 0.27, 0.06, 1)
np.concatenate([px[None], (fc * 255).astype(np.uint8)]).astype(np.uint8).tofile(A + "col.bin")
scale = []
for l in range(L):
    X = H[l] / np.linalg.norm(H[l], axis=1, keepdims=True)
    X[~keep] = 0; w, V = np.linalg.eigh(X.T @ X); Z = X @ V[:, ::-1][:, :64]
    s = float(np.abs(Z).max() / 127)
    # one scale per direction keeps the small directions precise
    d = np.abs(Z).max(0) / 127; Q = np.round(Z / d).astype(np.int8)
    Q.tofile(A + f"f{l:02d}.bin"); scale.append([round(float(v * v), 12) for v in d])
    i = rs.integers(0, N, 200); true = X[i] @ X.T; got = (Q[i] * d) @ (Q * d).T
    print(l, "cosine error mean %.4f  max %.3f" % (np.abs(true - got).mean(), np.abs(true - got).max()))
json.dump({"scale2": scale, **({} if keep.all() else {"empty": int((~keep).sum()), "products": json.load(open(D + "products.json"))})}, open(A + "meta.json", "w"))
print("clipped positions", (np.abs(pos) > 3).mean())

if name == "moon":
    # caption numbers: mean cosine between the black sky and the astronaut's black shadow, after each block
    g = np.asarray(photo.convert("L").resize((128, 128), Image.BOX)).astype(float); yy, xx = np.mgrid[0:128, 0:128]
    sky = ((yy < 8) & (xx < 40)).ravel(); shadow = ((yy > 78) & (yy < 110) & (xx < 50) & (g < 35)).ravel()
    U = H / np.linalg.norm(H, axis=2, keepdims=True)
    alike = [round(float((U[l][sky] @ U[l][shadow].T).mean()), 2) for l in range(L)]
    json.dump({"scale2": scale, "alike": alike}, open(A + "meta.json", "w")); print("sky ~ shadow", alike)
