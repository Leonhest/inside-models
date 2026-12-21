"""How every neuron of V-JEPA 2 behaves over varied clips: its place on its sheet, its usual and its strong response, and colours for the output. Runs on a machine with a graphics card: GPU=1. Clips: strips of 16 pictures in .local/vid/map, moves over photos in .local/ref, and the ball clips."""
import glob, sys; sys.path.insert(0, "tools"); from vid_look import *
import umap
OUT = "assets/vid/"; os.makedirs(OUT, exist_ok=True); rs = np.random.default_rng(0)
def cpu(x): x = x.float().cpu().numpy(); assert np.isfinite(x).all(), "not a number"; return x
def move(f):         # a slow move or zoom over a photo
    i = Image.open(f).convert("RGB"); w, h = i.size; s = min(w, h); a, b = [(rs.uniform(.45, .9) * s, rs.random(), rs.random()) for _ in range(2)]; o = []
    for k in range(16): t = k / 15; z, x, y = [p + (q - p) * t for p, q in zip(a, b)]; x *= w - z; y *= h - z; o.append(np.asarray(i.resize((256, 256), Image.BICUBIC, box=(x, y, x + z, y + z))))
    return np.stack(o)
CL = [strip(f) for f in sorted(glob.glob(".local/vid/map/*.jpg")) + [f".local/vid/{k}.png" for k in ("ball", "gone", "back")]]; R = sorted(glob.glob(".local/ref/*")); CL += [move(f) for f in rs.choice(R, min(50, len(R)), replace=False)]; print(len(CL), "clips", flush=True)
cap = {}; NET = {"watch": enc.layer, "guess": pred.layer, "decide": m.pooler.self_attention_layers}; S = {k: {"a": [], "p": [], "f": []} for k in NET}
for k, ls in NET.items():
    for l, b in enumerate(ls): b.mlp.fc2.register_forward_pre_hook(lambda m_, a, k=k, l=l: cap.__setitem__((k, l), a[0][0]))
al = torch.arange(2048, device=DEV)
def take(k, f):
    x = torch.stack([cap[k, l] for l in range(len(NET[k]))]); mo = rs.choice(8, 3, replace=False); S[k]["a"] += [cpu(x[:, g * 256:(g + 1) * 256].mean(1)) for g in mo]; q = torch.tensor(rs.choice(2048, 14, replace=False), device=DEV); S[k]["p"].append(cpu(x[:, q])); S[k]["f"].append(cpu(f[q]))
for j, c in enumerate(CL):
    v = video(c); h = encode(v); hid = {}; hk = m.pooler.self_attention_layers[2].register_forward_hook(lambda m_, a, o: hid.__setitem__(0, o[0][0])); decide(h); hk.remove(); take("watch", h[0]); take("decide", hid[0])
    r, q, t = al % 256 // 16, al % 16, al // 256; kind = j % 3; M = t >= rs.integers(3, 7) if kind == 0 else (r >= 4) & (r < 12) & (q >= 4) & (q < 12) if kind == 1 else t % 2 == 1; vis, hi = al[~M], al[M]; hs = encode(v, vis); g = guess(hs, vis, hi, 0)[0]; full = torch.zeros(2048, 1024, device=DEV); full[hi] = g; x = torch.stack([cap["guess", l] for l in range(12)])
    S["guess"]["a"] += [cpu(x[:, k * 256:(k + 1) * 256].mean(1)) for k in rs.choice(8, 3, replace=False)]; z = torch.tensor(rs.choice(2048, 14, replace=False), device=DEV); S["guess"]["p"].append(cpu(x[:, z])); S["guess"]["f"].append(cpu(g[:: max(1, len(g) // 14)]))
print("RAN", flush=True)
def sheets(name, cols):
    s = S[name]; whole, parts = np.stack(s["a"]), np.concatenate(s["p"], 1); x = np.concatenate(s["f"]); mu = x.mean(0); _, _, vt = np.linalg.svd(x - mu, full_matrices=False); pc = (x - mu) @ vt[:3].T; np.concatenate([mu, (vt[:3] / pc.std(0)[:, None]).ravel()]).astype("<f4").tofile(f"{OUT}{name}_pca.bin"); L, n = whole.shape[1:]; rows = -(-n // cols); slot = np.zeros((L, n), np.uint32); rng = np.zeros((L, n, 4), np.float32)
    for l in range(L):
        a, t = whole[:, l], parts[l]; lo, hi = np.percentile(a, [50, 98], axis=0); tl, th = np.percentile(t, [60, 99.3], axis=0); rng[l] = np.stack([lo, np.maximum(hi - lo, .02), tl, np.maximum(th - tl, .08)], 1)
        z = t - t.mean(0); z = (z / (np.linalg.norm(z, axis=0) + 1e-6)).T; p = umap.UMAP(n_neighbors=15, min_dist=.3, metric="cosine").fit_transform(z); order = np.argsort(p[:, 1])
        for r in range(rows): q = order[r * cols:(r + 1) * cols]; q = q[np.argsort(p[q, 0])]; slot[l, q] = r * cols + np.arange(len(q)) + (cols - len(q)) // 2
        print(name, l + 1, flush=True)
    slot.astype("<u4").tofile(f"{OUT}{name}_slot.bin"); rng.astype("<f4").tofile(f"{OUT}{name}_range.bin")
sheets("guess", 46); sheets("decide", 74); sheets("watch", 74); print("MAPS DONE", flush=True)
