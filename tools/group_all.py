"""Grouping for the other models, made the same way as for DINOv3 (features.py, layout.py, bake.py), so the pages can be compared.

usage: GPU=1 python tools/group_all.py features MODEL...     photo -> the numbers of 128 x 128 patches after every block, cut to their 64 strongest directions
       python tools/group_all.py layout                       -> assets/group/MODEL/PHOTO/{pos,col,fNN}.bin, meta.json
PHOTOS=groceries does one photo only. A folder that has its meta.json is left as it is, so remove that first to make it again.
Space photos go through whole at 2048 px. The 64 groceries go through one by one at 256 px.
"""
import glob, json, os, sys, time
for v in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1") if sys.argv[1] == "layout" else None
import numpy as np
from PIL import Image
PHOTOS = os.environ.get("PHOTOS", "moon,spacewalk,earth,groceries").split(","); TMP = ".local/group/"; OUT = "assets/group/"; os.makedirs(TMP, exist_ok=True)
shelf = lambda: np.array(json.load(open("assets/sig/shelf.json"))["label"])

def features(names):
    import torch, torch.nn.functional as F
    torch.set_grad_enabled(False); dev = "cuda" if os.environ.get("GPU") else "cpu"
    def norm(a, m, s): return ((torch.tensor(a.copy(), device=dev).float().permute(0, 3, 1, 2) / 255) - torch.tensor(m, device=dev)[:, None, None]) / torch.tensor(s, device=dev)[:, None, None]
    IM = ([.485, .456, .406], [.229, .224, .225]); HALF = ([.5] * 3, [.5] * 3)
    def qwen(eye, a, l2):       # the eyes read patches in squares of 2 x 2; put them back in rows
        n, S = a.shape[:2]; G = S // 32; x = norm(a, *HALF).reshape(n, 3, G, 2, 16, G, 2, 16).permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(-1, 3, 1, 16, 16).expand(-1, 3, 2, 16, 16).reshape(n * G * G * 4, -1)
        got = []; hs = [eye.blocks[0].register_forward_pre_hook(lambda m, a: got.append(a[0]))] + [b.register_forward_hook(lambda m, a, o: got.append(o[0] if isinstance(o, tuple) else o)) for b in eye.blocks]
        eye(x.to(eye.dtype), grid_thw=torch.tensor([[1, G * 2, G * 2]] * n, device=dev)); [h.remove() for h in hs]
        for g in got: yield eye.merger.norm(g).float().reshape(n, G, G, 2, 2, -1).permute(0, 1, 3, 2, 4, 5).reshape(n, 4 * G * G, -1)
    def make(name):
        if name == "siglip":
            from transformers import AutoModel; m = AutoModel.from_pretrained(".local/siglip2", dtype=torch.float32).eval().to(dev).vision_model
            return lambda a: (m.post_layernorm(h) for h in m(norm(a, *HALF), output_hidden_states=True, interpolate_pos_encoding=True).hidden_states)
        if name == "search":
            from transformers import Qwen3VLModel; m = Qwen3VLModel.from_pretrained(".local/qwen3vl-embed", dtype=torch.bfloat16, attn_implementation="sdpa").visual.eval().float().to(dev); return lambda a: qwen(m, a, 0)
        if name == "qwen":
            from transformers import AutoModelForImageTextToText; m = AutoModelForImageTextToText.from_pretrained(".local/qwen35", dtype=torch.float32, attn_implementation="sdpa").eval().model.visual.to(dev); return lambda a: qwen(m, a, 0)
        if name == "vjepa":
            from transformers import VJEPA2Model; m = VJEPA2Model.from_pretrained(".local/vjepa2", attn_implementation="sdpa", dtype=torch.float32).eval().to(dev).encoder
            def run(a):         # a still photo as one moment
                for b in m.layer:
                    for q in b.modules():
                        if hasattr(q, "grid_size"): q.grid_size = a.shape[1] // 16
                x = m.embeddings(norm(a, *IM)[:, None].expand(-1, 2, -1, -1, -1)); yield m.layernorm(x)
                for b in m.layer: x = b(x, None)[0]; yield m.layernorm(x)
            return run
        if name == "ijepa":         # patches of 14, so 128 x 128 of them are 1792 px, and a grocery 224 px
            sys.path.insert(0, "tools"); import ijepa; m = ijepa.IJepa()
            def run(a): x = F.interpolate(norm(a, *IM), size=a.shape[1] // 16 * 14, mode="bicubic", antialias=True); return (m.norm("target_encoder.norm", h) for h in m.layers(x))
            return run
        if name == "alexnet":       # five blocks; the last three see the whole photo at once, so they have no patches. Input: the pixels of each patch
            sys.path.insert(0, "tools"); import alexnet; m = alexnet.AlexNet(dev)
            def run(a):
                g = a.shape[1] // 16; x = norm(a, *IM); yield F.pixel_unshuffle(x, 16).flatten(2).transpose(1, 2)
                for y in m.convs(x): yield (F.adaptive_avg_pool2d(y, g) if y.shape[-1] > g else F.interpolate(y, size=(g, g), mode="bilinear")).flatten(2).transpose(1, 2)
            return run
        if name == "resnet":
            f = np.fromfile("assets/resnet/model.bin", "<f2").astype(np.float32); L = {}; at = 0       # the page's own weights
            for n, o, i, k, st in json.load(open("assets/resnet/meta.json"))["layers"]: w = torch.tensor(f[at:at + o * i * k * k].reshape(o, i, k, k), device=dev); at += o * i * k * k; L[n] = (w, torch.tensor(f[at:at + o], device=dev), st, k // 2); at += o
            c = lambda n, x: F.conv2d(x, L[n][0], L[n][1], stride=L[n][2], padding=L[n][3])
            def run(a):
                g = a.shape[1] // 16; to = lambda y: (F.adaptive_avg_pool2d(y, g) if y.shape[-1] > g else F.interpolate(y, size=(g, g), mode="bilinear") if y.shape[-1] < g else y).flatten(2).transpose(1, 2)
                x = F.max_pool2d(F.relu(c("stem", norm(a, *IM))), 3, 2, 1); yield to(x)
                for b in range(16): x = F.relu(c(f"{b}.3", F.relu(c(f"{b}.2", F.relu(c(f"{b}.1", x))))) + (c(f"{b}.s", x) if f"{b}.s" in L else x)); yield to(x)
            return run
    lab = shelf(); same = lab[:, None] == lab[None]; off = ~np.eye(64, dtype=bool)
    for name in names:
        run = make(name)
        for ph in PHOTOS:
            t = time.time(); im = np.asarray(Image.open(f"assets/{ph}/photo.jpg").convert("RGB")); assert im.shape == (2048, 2048, 3)
            keep = im.reshape(128, 16, 128, 16, 3).max((1, 3, 4)).ravel() > 24 if ph == "groceries" else np.ones(16384, bool); Z, D, C, extra = [], [], [], []
            if ph == "groceries":
                tiles = im.reshape(8, 256, 8, 256, 3).transpose(0, 2, 1, 3, 4).reshape(64, 256, 256, 3); parts = [[] for _ in range(99)]
                for k in range(0, 64, 16):
                    for l, h in enumerate(run(tiles[k:k + 16])): parts[l].append(h.cpu())
                hs = [torch.cat(p) for p in parts if p]
            else: hs = run(im[None])
            mask = torch.tensor(keep, device=dev)
            for h in hs:
                h = h.to(dev).float(); assert torch.isfinite(h).all(), "not a number"
                if ph == "groceries":
                    k = torch.tensor(keep.reshape(8, 16, 8, 16).transpose(0, 2, 1, 3).reshape(64, 256), device=dev).float()[..., None]; z = F.normalize((h * k).sum(1), dim=1); S = (z @ z.T).cpu().numpy(); extra.append([round(float(S[same & off].mean()), 3), round(float(S[~same].mean()), 3)])
                    h = h.reshape(8, 8, 16, 16, -1).permute(0, 2, 1, 3, 4).reshape(16384, -1)
                X = F.normalize(h.reshape(16384, -1), dim=1) * mask[:, None]; w, V = torch.linalg.eigh((X.T @ X).double()); P = X @ V.flip(1)[:, :64].float(); M = X[mask]; mu = M.mean(0)
                _, V2 = torch.linalg.eigh(((M - mu).T @ (M - mu)).double()); C.append(((M - mu) @ V2.flip(1)[:, :64].float()).cpu().numpy().astype(np.float32)); Z.append(P.cpu().numpy())
                if ph == "moon":
                    g = np.asarray(Image.fromarray(im).convert("L").resize((128, 128), Image.BOX)).astype(float); yy, xx = np.mgrid[0:128, 0:128]; sky = torch.tensor(((yy < 8) & (xx < 40)).ravel()); sh = torch.tensor(((yy > 78) & (yy < 110) & (xx < 50) & (g < 35)).ravel()); extra.append(round(float((X[sky] @ X[sh].T).mean()), 3))
            np.savez(f"{TMP}{name}_{ph}.npz", Z=np.stack(Z).astype(np.float32), C=np.stack(C), keep=keep, extra=np.array(extra))
            # a look at the last, a middle and the first block: three strongest directions as colours
            row = []
            for l in (0, len(C) // 2, len(C) - 1): c = np.zeros((16384, 3)); q = C[l][:, :3]; c[keep] = np.clip(.5 + q / q.std(0) * .22, 0, 1); row.append((c.reshape(128, 128, 3) * 255).astype(np.uint8))
            Image.fromarray(np.concatenate(row, 1)).save(f"{TMP}look_{name}_{ph}.png"); print(name, ph, len(Z), f"{time.time() - t:.0f}s", "extra", extra[0:1], extra[-1:], flush=True)
        del run; torch.cuda.empty_cache() if dev == "cuda" else None

def rigid(a, b): u, s, vt = np.linalg.svd(a.T @ b); return u @ vt
def one(f):
    import umap; name, ph = os.path.basename(f)[:-4].split("_"); d = np.load(f); Z, C, keep, extra = d["Z"], d["C"], d["keep"], d["extra"].tolist(); L, n = len(Z), keep.sum(); A = f"{OUT}{name}/{ph}/"
    if os.path.exists(A + "meta.json"): return f"{name} {ph} already there"
    os.makedirs(A, exist_ok=True); pos = np.zeros((L, n, 3), np.float32); col = np.zeros((L, n, 3), np.float32); t = time.time()
    for l in range(L - 1, -1, -1):
        init = "pca" if l == L - 1 else pos[l + 1] / np.abs(pos[l + 1]).max() * 10; p = umap.UMAP(n_components=3, n_neighbors=40, min_dist=.25, metric="euclidean", init=init, random_state=1, n_epochs=250).fit_transform(C[l]); p -= np.median(p, axis=0); p /= np.percentile(np.linalg.norm(p, axis=1), 95); c = C[l][:, :3] / C[l][:, :3].std(axis=0)
        if l < L - 1: p = p @ rigid(p, pos[l + 1]); c = c @ rigid(c, col[l + 1])
        pos[l], col[l] = p, c; print(name, ph, l, f"{time.time() - t:.0f}s", flush=True)
    full = lambda a: (lambda f: (f.__setitem__((slice(None), keep), a), f)[1])(np.zeros((L, 16384, 3), np.float32)); pos, col = full(pos), full(col)
    px = np.asarray(Image.open(f"assets/{ph}/photo.jpg").convert("RGB").resize((128, 128), Image.BOX)).reshape(-1, 3); px = np.where(keep[:, None], np.maximum(px, 0 if keep.all() else 1), 0); fc = np.clip(.5 + col * .27, .06, 1)
    (np.clip(pos / 3, -1, 1) * 32767).round().astype("<i2").tofile(A + "pos.bin"); cc = np.concatenate([px[None], (fc * 255).astype(np.uint8)]).astype(np.uint8); cc[:, ~keep] = 0; cc.tofile(A + "col.bin"); scale = []
    for l in range(L): d = np.maximum(np.abs(Z[l]).max(0) / 127, 1e-9); np.round(Z[l] / d).astype(np.int8).tofile(f"{A}f{l:02d}.bin"); scale.append([round(float(v * v), 14) for v in d])
    json.dump({"blocks": L - 1, "scale2": scale, **({} if keep.all() else {"empty": int((~keep).sum())}), **({"alike": extra} if ph == "moon" else {"products": extra} if ph == "groceries" else {})}, open(A + "meta.json", "w")); return f"DONE {name} {ph} {time.time() - t:.0f}s"

if __name__ == "__main__":
    if sys.argv[1] == "features": features(sys.argv[2:] or ["siglip", "search", "qwen", "vjepa", "resnet"])
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(int(os.environ.get("JOBS", 8))) as ex:
            for r in ex.map(one, sorted(glob.glob(TMP + "*.npz"), key=lambda f: -os.path.getsize(f))): print(r, flush=True)
        print("ALL DONE", flush=True)
