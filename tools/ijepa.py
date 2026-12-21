"""I-JEPA (ViT-H/14, ImageNet-22K) from the parts that tools/ijepa_fetch.py takes out of Meta's file: the eyes (32 blocks) and the guesser (12 blocks).

usage: python tools/ijepa.py export     -> assets/ijepa/ for js/ijepa.js: 8 bits a number with a scale per 32 numbers. The same rounded weights then run here: test.* to check the browser against
       GPU=1 python tools/ijepa.py map  -> how every neuron behaves over many photos: its place on its sheet, its usual and its strong response, colours for the output
"""
import glob, json, os, sys, numpy as np, torch, torch.nn.functional as F
from PIL import Image
torch.set_grad_enabled(False); DIR = ".local/ijepa/"; OUT = "assets/ijepa/"; DEV = "cuda" if os.environ.get("GPU") else "cpu"
if DEV == "cpu": torch.set_num_threads(4)
M, S = torch.tensor([.485, .456, .406]), torch.tensor([.229, .224, .225]); pre = lambda a: ((torch.tensor(np.array(a)).float() / 255 - M) / S).movedim(-1, -3).to(DEV)
def load():
    names = json.load(open(DIR + "names.json")); mm = np.memmap(DIR + "weights.bin", np.uint8, "r"); return {k: torch.from_numpy(np.frombuffer(mm[v["at"]:v["at"] + v["bytes"]].tobytes(), np.float32).copy()).reshape(v["shape"]).to(DEV) for k, v in names.items()}
class IJepa:
    def __init__(s, w=None): s.w = w or load(); s.fire = {}; s.hid = {}; s.keep = False
    def norm(s, k, x): return F.layer_norm(x, x.shape[-1:], s.w[k + ".weight"], s.w[k + ".bias"], 1e-6)
    def lin(s, k, x): return F.linear(x, s.w[k + ".weight"], s.w[k + ".bias"])
    def block(s, p, x, look=False):
        B, N, D = x.shape; q, k, v = s.lin(p + "attn.qkv", s.norm(p + "norm1", x)).reshape(B, N, 3, 16, D // 16).permute(2, 0, 3, 1, 4)
        if look: return (q @ k.transpose(-1, -2) * (D // 16) ** -.5).softmax(-1)
        x = x + s.lin(p + "attn.proj", F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)); f = F.gelu(s.lin(p + "mlp.fc1", s.norm(p + "norm2", x)))
        if s.keep: s.fire[p] = f
        x = x + s.lin(p + "mlp.fc2", f)
        if s.keep: s.hid[p] = x
        return x
    def start(s, im):        # pictures (B, 3, H, W); larger ones than 224 stretch the places it learned
        x = F.conv2d(im, s.w["target_encoder.patch_embed.proj.weight"], s.w["target_encoder.patch_embed.proj.bias"], stride=14); g = x.shape[-1]; p = s.w["target_encoder.pos_embed"].reshape(1, 16, 16, -1).permute(0, 3, 1, 2); p = p if g == 16 else F.interpolate(p, size=(g, g), mode="bicubic", align_corners=False); return (x + p).flatten(2).transpose(1, 2)
    def layers(s, im, see=None):
        x = s.start(im); x = x if see is None else x[:, see]; yield x
        for l in range(32): x = s.block(f"target_encoder.blocks.{l}.", x); yield x
    def eyes(s, im, see=None):
        for x in s.layers(im, see): pass
        return s.norm("target_encoder.norm", x)
    def guess(s, h, see, hide):     # h: what the eyes saw. Returns what they would have said about the hidden patches
        P = s.w["predictor.predictor_pos_embed"]; x = torch.cat([s.lin("predictor.predictor_embed", h) + P[:, see], (s.w["predictor.mask_token"] + P[:, hide]).expand(len(h), -1, -1)], 1)
        for l in range(12): x = s.block(f"predictor.predictor_blocks.{l}.", x)
        return s.lin("predictor.predictor_proj", s.norm("predictor.predictor_norm", x[:, len(see):]))
ln = lambda h: F.layer_norm(h, h.shape[-1:])
def square(f, n=224): i = Image.open(f).convert("RGB"); w, h = i.size; q = min(w, h); return i.resize((n, n), Image.BICUBIC, box=((w - q) / 2, (h - q) / 2, (w + q) / 2, (h + q) / 2))
al = torch.arange(256); r, c = al // 16, al % 16; middle = (r >= 5) & (r < 11) & (c >= 5) & (c < 11); VIS, HID = al[~middle], al[middle]

def export():
    os.makedirs(OUT, exist_ok=True); m = IJepa(); w = m.w; T = {k: pre(square(f"assets/{k}/photo.jpg"))[None] for k in ("moon", "spacewalk", "earth")}; first = {k: m.eyes(v) for k, v in T.items()}
    for k, v in T.items():
        t = ln(first[k])[0]; mu = t.mean(0); g = m.guess(m.eyes(v, VIS), VIS, HID)[0]; S_ = F.normalize(g - mu, dim=1) @ F.normalize(t - mu, dim=1).T; print(k, "guess against the truth %.3f, against other patches %.3f" % (S_[torch.arange(len(HID)), HID].mean(), S_.mean()), flush=True)
    class File:
        def __init__(s): s.b, s.at, s.n = [], {}, 0
        def add(s, name, d): s.at[name] = s.n // 16; s.b.append(d); s.n += len(d); p = -s.n % 16; s.b.append(b"\0" * p); s.n += p
        def vec(s, name, v): s.add(name, v.contiguous().float().numpy().tobytes())
        def m8(s, name, x): o, i = x.shape; g = x.reshape(o, i // 32, 32); c = g.abs().amax(-1, keepdim=True).clamp_min(1e-7).half().float().clamp_min(1e-7); q = (g / c * 127).round().clamp(-127, 127); s.add(name, q.to(torch.int8).numpy().tobytes()); s.add(name + "_s", c[..., 0].half().numpy().tobytes()); return (q / 127 * c).reshape(o, i)
        def lin(s, name, k): w[k + ".weight"] = s.m8(name, w[k + ".weight"]); s.vec(name + "_b", w[k + ".bias"])
        def norm(s, name, k): s.vec(name, w[k + ".weight"]); s.vec(name + "_b", w[k + ".bias"])
        def save(s, p): open(OUT + p, "wb").write(b"".join(s.b)); return s.at
    A = File(); k = "target_encoder.patch_embed.proj"; pe = torch.zeros(1280, 608); pe[:, :588] = w[k + ".weight"].reshape(1280, -1); w[k + ".weight"] = A.m8("pe", pe)[:, :588].reshape(1280, 3, 14, 14); A.vec("pe_b", w[k + ".bias"]); A.vec("pos", w["target_encoder.pos_embed"][0]); A.norm("fin", "target_encoder.norm")
    P = "predictor.predictor_"; A.lin("ge", P + "embed"); A.vec("mask", w["predictor.mask_token"][0, 0]); A.vec("gpos", w[P + "pos_embed"][0]); A.norm("gfin", P + "norm"); A.lin("gout", P + "proj"); at = {"all": A.save("all.bin")}
    for name, n, p in (("eyes", 32, "target_encoder.blocks."), ("guess", 12, P + "blocks.")):
        for l in range(n): f = File(); q = f"{p}{l}."; f.lin("qkv", q + "attn.qkv"); f.lin("o", q + "attn.proj"); f.lin("up", q + "mlp.fc1"); f.lin("down", q + "mlp.fc2"); f.norm("n1", q + "norm1"); f.norm("n2", q + "norm2"); at[name] = f.save(f"{name[0]}{l:02}.bin")
    json.dump({"at": at}, open(OUT + "meta.json", "w")); m.keep = True; ref, blob, n = {}, [], [0]
    def put(k, v): d = v.float().contiguous().numpy().tobytes(); ref[k] = [n[0], list(v.shape)]; blob.append(d); n[0] += len(d)
    for k, v in T.items(): print(k, "rounded against original %.5f" % torch.cosine_similarity(m.eyes(v), first[k], dim=-1).mean(), flush=True)
    square("assets/moon/photo.jpg").save(OUT + "test.png"); h = m.eyes(T["moon"]); E = "target_encoder.blocks."; put("hid", torch.stack([m.hid[f"{E}{l}."][0, ::16] for l in range(32)])); put("fire", m.fire[E + "20."][0, ::16]); put("fin", h[0]); put("look", m.block(E + "20.", m.hid[E + "19."], True)[0, :, 100])
    h = m.eyes(T["moon"], VIS); put("seen", h[0]); g = m.guess(h, VIS, HID); put("guess", g[0]); open(OUT + "test.bin", "wb").write(b"".join(blob)); json.dump(ref, open(OUT + "test.json", "w")); print("EXPORTED")

def maps():
    import umap; from concurrent.futures import ProcessPoolExecutor; os.makedirs(OUT, exist_ok=True); m = IJepa(); m.keep = True; rs = np.random.default_rng(0); crops = []
    for f in sorted(glob.glob(".local/ref/*")):
        im = Image.open(f).convert("RGB"); w, h = im.size
        for k in range(4): s = int(min(w, h) * (1 if k == 0 else rs.uniform(.35, .9))); x, y = rs.integers(0, w - s + 1), rs.integers(0, h - s + 1); crops.append(np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BICUBIC)))
    X = np.stack(crops); print(len(X), "crops", flush=True); E = {"eyes": ("target_encoder.blocks.", 32), "guess": ("predictor.predictor_blocks.", 12)}; A = {k: [] for k in E}; B = {k: [] for k in E}; L = {k: [] for k in E}; mean = 0
    np_ = lambda t: t.float().cpu().numpy()
    for i in range(0, len(X), 16):
        v = pre(X[i:i + 16]); q = torch.tensor(rs.choice(256, 24, replace=False), device=DEV); h = m.eyes(v); mean = mean + np_(ln(h).mean(1).sum(0)); f = [m.fire[f"{E['eyes'][0]}{l}."] for l in range(32)]; A["eyes"].append(np.stack([np_(a.mean(1)) for a in f])); B["eyes"].append(np.stack([np_(a[:, q].flatten(0, 1)) for a in f])); L["eyes"].append(np_(h[:, q].flatten(0, 1)))
        a, b = rs.integers(5, 9, 2); y, x = rs.integers(0, 17 - a), rs.integers(0, 17 - b); hide = (r >= y) & (r < y + a) & (c >= x) & (c < x + b); vis, hid = al[~hide].to(DEV), al[hide].to(DEV); g = m.guess(m.eyes(v, vis), vis, hid); q = torch.tensor(rs.choice(256, 24, replace=False), device=DEV)
        f = [m.fire[f"{E['guess'][0]}{l}."] for l in range(12)]; A["guess"].append(np.stack([np_(a.mean(1)) for a in f])); B["guess"].append(np.stack([np_(a[:, q].flatten(0, 1)) for a in f])); L["guess"].append(np_(g[:, :: max(1, g.shape[1] // 8)].flatten(0, 1)))
    (mean / len(X)).astype("<f4").tofile(OUT + "mean.bin"); jobs = []
    for k in E:
        x = np.concatenate(L[k]); x = x[rs.choice(len(x), min(len(x), 8000), replace=False)]; mu = x.mean(0); _, _, vt = np.linalg.svd(x - mu, full_matrices=False); pc = (x - mu) @ vt[:3].T; np.concatenate([mu, (vt[:3] / pc.std(0)[:, None]).ravel()]).astype("<f4").tofile(f"{OUT}{k}_pca.bin")
        a, b = np.concatenate(A[k], 1), np.concatenate(B[k], 1); assert np.isfinite(b).all(); jobs += [(k, l, a[l], b[l][rs.choice(b.shape[1], min(b.shape[1], 6000), replace=False)], {"eyes": 80, "guess": 46}[k]) for l in range(E[k][1])]
    print("RAN", flush=True); got = {k: {} for k in E}
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 8))) as ex:
        for k, l, s, g in ex.map(sheet, jobs): got[k][l] = (s, g); print(k, l + 1, flush=True)
    for k in E: np.stack([got[k][l][0] for l in range(E[k][1])]).astype("<u4").tofile(f"{OUT}{k}_slot.bin"); np.stack([got[k][l][1] for l in range(E[k][1])]).astype("<f4").tofile(f"{OUT}{k}_range.bin")
    print("MAPS DONE", flush=True)
def sheet(j):
    import umap; k, l, a, t, cols = j; n = a.shape[1]; lo, hi = np.percentile(a, [50, 98], axis=0); tl, th = np.percentile(t, [60, 99.3], axis=0); g = np.stack([lo, np.maximum(hi - lo, .02), tl, np.maximum(th - tl, .08)], 1); z = t - t.mean(0); z = (z / (np.linalg.norm(z, axis=0) + 1e-6)).T; p = umap.UMAP(n_neighbors=15, min_dist=.3, metric="cosine", random_state=1).fit_transform(z); o = np.argsort(p[:, 1]); s = np.zeros(n, np.uint32)
    for y in range(-(-n // cols)): q = o[y * cols:(y + 1) * cols]; q = q[np.argsort(p[q, 0])]; s[q] = y * cols + np.arange(len(q)) + (cols - len(q)) // 2
    return k, l, s, g
if __name__ == "__main__": {"export": export, "map": maps}[sys.argv[1]]()
