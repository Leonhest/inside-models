"""Groceries: the same 64 crops as every model sees them. For each model a flat map, how alike every pair is, and how often the nearest one is the same product.

usage: shelf_all.py [MODEL...]   -> assets/shelf/MODEL.json {at, sim, near, top7}
One vector a crop: the summary token (DINOv3), the model's own summary (SigLIP 2, Qwen search), else the mean over all patches after the last block.
"""
import json, os, sys, numpy as np, torch, umap
from PIL import Image
torch.set_grad_enabled(False); torch.set_num_threads(4); OUT = "assets/shelf/"; os.makedirs(OUT, exist_ok=True); lab = np.array(json.load(open("assets/sig/shelf.json"))["label"])
sh = Image.open("assets/groceries/photo.jpg").convert("RGB"); crop = lambda i, n: np.asarray(sh.crop((i % 8 * 256, i // 8 * 256, i % 8 * 256 + 256, i // 8 * 256 + 256)).resize((n, n), Image.BICUBIC)) / 255
def X(n, m=(.485, .456, .406), s=(.229, .224, .225)): return torch.tensor(((np.stack([crop(i, n) for i in range(64)]) - m) / s).transpose(0, 3, 1, 2), dtype=torch.float32)
def dino(state=None):
    from transformers import AutoModel; m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True, dtype=torch.float32).eval()
    if state: m.load_state_dict({("model." + k if k.startswith("layer.") else k): v for k, v in torch.load(state).items()})
    return m(X(224)).last_hidden_state[:, 0]
def resnet():       # torchvision's ResNet-50, without needing torchvision here
    f = np.fromfile("assets/resnet/model.bin", "<f2").astype(np.float32); L = {}; at = 0; F = torch.nn.functional
    for n, o, i, k, st in json.load(open("assets/resnet/meta.json"))["layers"]: w = torch.tensor(f[at:at + o * i * k * k].reshape(o, i, k, k)); at += o * i * k * k; L[n] = (w, torch.tensor(f[at:at + o]), st, k // 2); at += o
    c = lambda n, x: F.conv2d(x, L[n][0], L[n][1], stride=L[n][2], padding=L[n][3]); x = F.max_pool2d(F.relu(c("stem", X(224))), 3, 2, 1)
    for b in range(16): x = F.relu(c(f"{b}.3", F.relu(c(f"{b}.2", F.relu(c(f"{b}.1", x))))) + (c(f"{b}.s", x) if f"{b}.s" in L else x))
    return x.mean((2, 3))
def qwen():
    from transformers import AutoModelForImageTextToText; m = AutoModelForImageTextToText.from_pretrained(".local/qwen35", dtype=torch.float32, attn_implementation="sdpa").eval().model.visual; G = 14; r = []
    for i in range(64):
        a = torch.tensor(crop(i, 448), dtype=torch.float32).permute(2, 0, 1) * 2 - 1; a = a.reshape(3, G, 2, 16, G, 2, 16).permute(1, 4, 2, 5, 0, 3, 6).reshape(-1, 3, 1, 16, 16).expand(-1, 3, 2, 16, 16).reshape(G * G * 4, -1); r.append(m(a, grid_thw=torch.tensor([[1, 28, 28]])).pooler_output.reshape(196, -1).mean(0))
    return torch.stack(r)
def vjepa():
    from transformers import VJEPA2Model; m = VJEPA2Model.from_pretrained(".local/vjepa2", attn_implementation="sdpa", dtype=torch.float32).eval().encoder; x = X(256); r = []
    for i in range(64): h = m(x[i][None, None].expand(1, 16, -1, -1, -1)).last_hidden_state[0]; r.append(h.mean(0))
    return torch.stack(r)
def ijepa_():
    sys.path.insert(0, "tools"); import ijepa; return ijepa.IJepa().eyes(X(224).to(ijepa.DEV)).mean(1).cpu()
def alexnet_():     # block 7, the last one before the names
    sys.path.insert(0, "tools"); import alexnet; return alexnet.AlexNet().all(X(224))[6]
saved = lambda f, d: torch.tensor(np.fromfile(f, "<f2").reshape(-1, d)[:64].astype(np.float32))
MODELS = {"dino": dino, "resnet": resnet, "siglip": lambda: saved("assets/sig/shelf_siglip.bin", 768), "search": lambda: saved("assets/emb/shelf.bin", 2048), "qwen": qwen, "vjepa": vjepa, "ijepa": ijepa_, "alexnet": alexnet_}
for name in sys.argv[1:] or MODELS:
    f = MODELS[name]().numpy(); f /= np.linalg.norm(f, axis=1, keepdims=True); S = f @ f.T; C = S.copy(); np.fill_diagonal(C, -9); o = np.argsort(-C, 1)
    p = umap.UMAP(n_neighbors=8, min_dist=.6, spread=1.2, metric="cosine", random_state=3).fit_transform(f); p = (p - p.min(0)) / (p.max(0) - p.min(0)); p = .6 * np.stack([np.argsort(np.argsort(p[:, k])) for k in (0, 1)], 1) / 63 + .4 * p
    for _ in range(4000):      # push crops apart, along the shorter way, until none cover each other
        d = p[:, None] - p[None] + 1e-6 * np.sign(np.arange(64)[:, None, None] - np.arange(64)[None, :, None]); a = np.abs(d) + np.eye(64)[..., None] * 9; over = np.clip(.113 - a.max(-1), 0, None); ax = a.argmax(-1)
        if over.max() < .002: break
        push = np.zeros((64, 64, 2)); np.put_along_axis(push, ax[..., None], (over * np.sign(np.take_along_axis(d, ax[..., None], 2)[..., 0]))[..., None], 2); p = np.clip(p + push.sum(1) * .25, 0, 1)
    out = {"at": p.round(4).tolist(), "sim": [[round(float(v), 3) for v in r] for r in S], "near": int((lab[o[:, 0]] == lab).sum()), "top7": round(float((lab[o[:, :7]] == lab[:, None]).mean()), 3)}; json.dump(out, open(f"{OUT}{name}.json", "w"), separators=(",", ":")); print(name, out["near"], "of 64; top 7", out["top7"], "overlap", round(float(over.max()), 3), flush=True)
