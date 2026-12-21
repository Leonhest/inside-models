"""Where each neuron sits on its sheet, and how strong its usual and its top response is.

Runs the model on crops of varied pictures. Neurons of a block that fire for the same patches are placed
next to each other (UMAP of their responses, then fitted to a 64 x 48 grid).
"""
import glob, time, numpy as np, torch, umap
from PIL import Image
from scipy.optimize import linear_sum_assignment
from transformers import AutoModel
A = "assets/live/"; rs = np.random.default_rng(0)
m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True).eval()
box = []
for n, mod in m.named_modules():
    if n.endswith("mlp.up_proj"): mod.register_forward_hook(lambda a, b, o: box.append(torch.nn.functional.gelu(o)[:, 5:].numpy().astype(np.float32)))
crops = []
for f in sorted(glob.glob(".local/ref/*")):
    im = Image.open(f).convert("RGB"); w, h = im.size
    for k in range(4):
        s = int(min(w, h) * (1 if k == 0 else rs.uniform(.35, .9))); x, y = rs.integers(0, w - s + 1), rs.integers(0, h - s + 1)
        crops.append(np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BICUBIC)))
X = ((np.stack(crops) / 255 - [.485, .456, .406]) / [.229, .224, .225]).transpose(0, 3, 1, 2).astype(np.float32); print(len(X), "crops")
pick = np.stack([rs.choice(196, 24, replace=False) for _ in X]); means = [[] for _ in range(12)]; toks = [[] for _ in range(12)]; last = []
for i in range(0, len(X), 8):
    box.clear()
    with torch.inference_mode(): last.append(m(torch.tensor(X[i:i + 8])).last_hidden_state[:, 5:].numpy())
    for l in range(12):
        means[l].append(box[l].mean(1)); toks[l].append(np.take_along_axis(box[l], pick[i:i + 8, :, None], 1).reshape(-1, 3072))
last = np.concatenate(last).reshape(-1, 768); mu = last.mean(0); u, s, vt = np.linalg.svd(last[rs.choice(len(last), 8000, replace=False)] - mu, full_matrices=False); pc = (last - mu) @ vt[:3].T
np.concatenate([mu, (vt[:3] / pc.std(0)[:, None]).ravel()]).astype("<f4").tofile(A + "pca.bin")
gy, gx = np.mgrid[0:48, 0:64]; grid = np.stack([gx.ravel() / 63, gy.ravel() / 47], 1)
slot = np.zeros((12, 3072), np.uint32); rng = np.zeros((12, 3072, 4), np.float32)
for l in range(12):
    t0 = time.time(); a = np.concatenate(means[l]); t = np.concatenate(toks[l])
    lo, hi = np.percentile(a, [50, 98], axis=0); tl, th = np.percentile(t, [60, 99.3], axis=0)
    rng[l] = np.stack([lo, np.maximum(hi - lo, .03), tl, np.maximum(th - tl, .15)], 1)
    z = t - t.mean(0); z = (z / (np.linalg.norm(z, axis=0) + 1e-6)).T
    p = umap.UMAP(n_neighbors=15, min_dist=.3, metric="cosine", random_state=1).fit_transform(z)
    r = np.stack([np.argsort(np.argsort(p[:, k])) for k in (0, 1)], 1) / 3071; q = (p - np.percentile(p, 1, 0)) / (np.percentile(p, 99, 0) - np.percentile(p, 1, 0)); q = .5 * r + .5 * np.clip(q, 0, 1)
    c = ((q[:, None] - grid[None]) ** 2).sum(-1); _, g = linear_sum_assignment(c); slot[l] = g
    inv = np.argsort(g).reshape(48, 64); nb = (z[inv[:, :-1].ravel()] * z[inv[:, 1:].ravel()]).sum(1).mean(); print(l + 1, "neighbour correlation %.2f (random %.2f)" % (nb, (z[rs.permutation(3072)] * z).sum(1).mean()), "%.0fs" % (time.time() - t0), flush=True)
slot.astype("<u4").tofile(A + "slot.bin"); rng.astype("<f4").tofile(A + "range.bin")
