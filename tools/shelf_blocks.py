"""Groceries, block by block: how many of the 64 crops have the same product as nearest neighbour after every block of every model.

usage: shelf_blocks.py [MODEL...]   -> assets/shelf/blocks.json {MODEL: {blocks: [...], end: n or null}}
The same measure for all: the mean over all patches, after the model's own last norm where it has one. end: what the Groceries tab shows, when that is not the last block but a summary the model makes itself.
"""
import json, os, re, sys, torch
src = open("tools/shelf_all.py").read().split("\nsaved = ")[0]; exec(src); names = sys.argv[1:] or ["dino", "resnet", "siglip", "search", "qwen", "vjepa", "ijepa"]; TO = OUT + "blocks.json"
def score(f): f = f.double(); f = f / f.norm(dim=1, keepdim=True); S = f @ f.T; S.fill_diagonal_(-9); return int((lab[S.argmax(1).numpy()] == lab).sum())
one_ = lambda o: o[0] if isinstance(o, tuple) else o
def hooked(blocks, run, n, norm=lambda h: h, skip=0):       # run(i) sends crop i through; keeps the mean over the patches after each block
    got = [[] for _ in blocks]; hs = [b.register_forward_hook(lambda m, a, o, l=l: got[l].append(norm(one_(o)).reshape(-1, one_(o).shape[-1])[skip:].mean(0))) for l, b in enumerate(blocks)]; ends = [run(i) for i in range(n)]; [h.remove() for h in hs]; assert all(len(g) == n for g in got); return [score(torch.stack(g)) for g in got], ends
def dino_(state=None):
    from transformers import AutoModel; m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True, dtype=torch.float32).eval()
    if state: m.load_state_dict({("model." + k if k.startswith("layer.") else k): v for k, v in torch.load(state).items()})
    x = X(224); L = next(q for n, q in m.named_modules() if n.split(".")[-1] == "layer"); b, e = hooked(L, lambda i: m(x[i:i + 1]).last_hidden_state[0, 0], 64, m.norm, 5); return b, score(torch.stack(e))
def eyes(m, x): return lambda i: m(x(i), grid_thw=torch.tensor([[1, 28, 28]]))
def pieces(i): a = torch.tensor(crop(i, 448), dtype=torch.float32).permute(2, 0, 1) * 2 - 1; G = 14; return a.reshape(3, G, 2, 16, G, 2, 16).permute(1, 4, 2, 5, 0, 3, 6).reshape(-1, 3, 1, 16, 16).expand(-1, 3, 2, 16, 16).reshape(G * G * 4, -1)
def resnet_():
    f = np.fromfile("assets/resnet/model.bin", "<f2").astype(np.float32); L = {}; at = 0; F = torch.nn.functional
    for n, o, i, k, st in json.load(open("assets/resnet/meta.json"))["layers"]: w = torch.tensor(f[at:at + o * i * k * k].reshape(o, i, k, k)); at += o * i * k * k; L[n] = (w, torch.tensor(f[at:at + o]), st, k // 2); at += o
    c = lambda n, x: F.conv2d(x, L[n][0], L[n][1], stride=L[n][2], padding=L[n][3]); x = F.max_pool2d(F.relu(c("stem", X(224))), 3, 2, 1); r = []
    for b in range(16): x = F.relu(c(f"{b}.3", F.relu(c(f"{b}.2", F.relu(c(f"{b}.1", x))))) + (c(f"{b}.s", x) if f"{b}.s" in L else x)); r.append(score(x.mean((2, 3))))
    return r, None
def siglip_():
    from transformers import AutoModel; m = AutoModel.from_pretrained(".local/siglip2", dtype=torch.float32).eval().vision_model; x = X(224, .5, .5); b, e = hooked(m.encoder.layers, lambda i: m(x[i:i + 1]).pooler_output[0], 64, m.post_layernorm); return b, score(torch.stack(e))
def search_():
    from transformers import Qwen3VLModel; m = Qwen3VLModel.from_pretrained(".local/qwen3vl-embed", dtype=torch.float32, attn_implementation="sdpa").visual.eval(); return hooked(m.blocks, eyes(m, pieces), 64)[0], json.load(open(OUT + "search.json"))["near"]
def qwen_():
    from transformers import AutoModelForImageTextToText; m = AutoModelForImageTextToText.from_pretrained(".local/qwen35", dtype=torch.float32, attn_implementation="sdpa").eval().model.visual; run = eyes(m, pieces); b, e = hooked(m.blocks, lambda i: run(i).pooler_output.reshape(196, -1).mean(0), 64); return b, score(torch.stack(e))
def vjepa_():
    from transformers import VJEPA2Model; m = VJEPA2Model.from_pretrained(".local/vjepa2", attn_implementation="sdpa", dtype=torch.float32).eval().encoder; x = X(256); return hooked(m.layer, lambda i: m(x[i][None, None].expand(1, 16, -1, -1, -1)) and None, 64, m.layernorm)[0], None
def ijepa_all():
    sys.path.insert(0, "tools"); import ijepa; m = ijepa.IJepa(); x = X(224); got = [[] for _ in range(33)]
    for k in range(0, 64, 16):
        for l, h in enumerate(m.layers(x[k:k + 16])): got[l].append(m.norm("target_encoder.norm", h).mean(1))
    return [score(torch.cat(g)) for g in got[1:]], None
def alexnet_all():      # blocks 6 to 8 have no patches. The tab shows block 7, the last one before the names
    sys.path.insert(0, "tools"); import alexnet; r = [score(y.mean((2, 3)) if y.dim() == 4 else y) for y in alexnet.AlexNet().all(X(224))]; assert r[6] == json.load(open(OUT + "alexnet.json"))["near"]; return r, None
RUN = {"alexnet": alexnet_all, "dino": dino_, "resnet": resnet_, "siglip": siglip_, "search": search_, "qwen": qwen_, "vjepa": vjepa_, "ijepa": ijepa_all}
import fcntl, time
for n in names:
    t = time.time(); b, e = RUN[n](); near = json.load(open(f"{OUT}{n}.json"))["near"]; shown = b[-1] if e is None else e; print(n, b, "end", e, "| the tab says", near, "" if shown == near else "DIFFERENT", f"{time.time() - t:.0f}s", flush=True)
    with open(".local/blocks.lock", "w") as k: fcntl.flock(k, fcntl.LOCK_EX); d = json.load(open(TO)) if os.path.exists(TO) else {}; d[n] = {"blocks": b, "end": e}; json.dump(d, open(TO, "w"), separators=(",", ":"))
