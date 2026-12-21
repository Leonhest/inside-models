"""How every neuron of Qwen3-VL-Embedding behaves over photos and words: its place on its sheet, its usual and its strong response, colours for the output, and the 64 groceries plus three space photos. Runs on a machine with a graphics card: GPU=1."""
import glob, os, sys, time; sys.path.insert(0, "tools"); from emb_look import *
import umap
OUT = "assets/emb/"; os.makedirs(OUT, exist_ok=True)
def cpu(x):
    x = x.float().cpu().numpy(); assert np.isfinite(x).all(), 'not a number'; return x

for n, p in m.named_parameters():          # the same rounding as in the browser
    if p.ndim == 2 and "pos_embed" not in n: g = p.data.reshape(-1, 32); s = g.abs().amax(-1, keepdim=True).clamp_min(1e-7).half().float().clamp_min(1e-7); p.copy_(((g / s * 127).round() / 127 * s).reshape(p.shape))
cap = {"eye": {}, "read": {}}
for l, b in enumerate(eye.blocks): b.mlp.linear_fc2.register_forward_pre_hook(lambda m_, a, l=l: cap["eye"].__setitem__(l, a[0].reshape(-1, 4096)))
for l, b in enumerate(lm.layers): b.mlp.down_proj.register_forward_pre_hook(lambda m_, a, l=l: cap["read"].__setitem__(l, a[0][0]))
tail = lambda o: unit(o.last_hidden_state[0])[-1]; PH = [crop(i) for i in range(64)] + [photo(n, g) for n, g in GAZE.items()]
for f in sorted(glob.glob(".local/ref/*")):
    i = Image.open(f).convert("RGB"); w, h = i.size; s = min(w, h); PH.append(i.resize((N, N), Image.BICUBIC, box=((w - s) / 2, (h - s) / 2, (w + s) / 2, (h + s) / 2)))
rs = np.random.default_rng(0); P0 = ids().index(PAD); VEC = []; S = {k: [] for k in ("ea", "ep", "ra", "rp", "ta", "tp", "ef", "rf", "tf")}; print(len(PH), "photos", flush=True)
for j, im in enumerate(PH):
    o = run(img=im); VEC.append(cpu(tail(o))); pick = torch.tensor(rs.choice(196, 8, replace=False))
    if j < 64 and j % 4: continue
    e = torch.stack([cap["eye"][l].reshape(196, 4, 4096).mean(1) for l in range(24)]); r = torch.stack([cap["read"][l].abs() for l in range(28)])
    S["ea"].append(cpu(e.mean(1))); S["ep"].append(cpu(e[:, pick])); S["ra"].append(cpu(r[:, -1])); S["rp"].append(cpu(r[:, P0 + pick])); S["rf"].append(cpu(o.last_hidden_state[0, P0 + pick])); S["ef"].append(cpu(eye(patches(im), grid_thw=torch.tensor([[1, G * 2, G * 2]])).pooler_output[pick]))
things = "astronaut,visor,boot,flag,shadow,rocket,moon,ocean,cloud,desert,star,glove,camera,milk,bottle,chocolate,brown cheese,bread,butter,ice cream,washing powder,peanut butter,juice,banana,apple,fish,meat,egg,coffee,beer,hand,face,hair,child,woman,old man,crowd,dog,cat,horse,bird,bear,insect,tree,flower,forest,mountain,river,beach,snow,fire,house,church,bridge,city,window,car,bus,train,bicycle,ship,airplane,table,chair,lamp,book,phone,computer,clock,key,bag,shoe,hat,glasses,ball,guitar,painting,map,barcode,receipt,shelf,kitchen,school,hospital,garden,stadium,tower,stone,water,metal,glass,gold".split(",")
for t in [h.format(x) for x in things for h in ("{}", "a red {} on a table", "where can I buy a {}?")]: o = run(t); r = torch.stack([cap["read"][l].abs() for l in range(28)]); S["ta"].append(cpu(r[:, -1])); S["tp"].append(cpu(r[:, 14:-6][:, ::2])); S["tf"].append(cpu(o.last_hidden_state[0, 14:]))
words = ["an object", "a wall", "the background", "a person", "a color", "food", "the floor", "a building", "an animal", "a machine", "a shape", "nothing"]; np.stack([cpu(tail(run(w))) for w in words]).astype("<f4").tofile(OUT + "plain.bin"); np.stack(VEC[:67]).astype("<f2").tofile(OUT + "shelf.bin"); print("RAN", flush=True)
def colours(x, f): mu = x.mean(0); _, _, vt = np.linalg.svd(x[rs.choice(len(x), min(len(x), 3000), replace=False)] - mu, full_matrices=False); pc = (x - mu) @ vt[:3].T; np.concatenate([mu, (vt[:3] / pc.std(0)[:, None]).ravel()]).astype("<f4").tofile(f)
def sheets(whole, parts, cols, name):       # whole: input x block x neuron, parts: block x piece x neuron. UMAP, then rows filled from top to bottom, so neighbours stay neighbours
    L, n = whole.shape[1:]; rows = -(-n // cols); slot = np.zeros((L, n), np.uint32); rng = np.zeros((L, n, 4), np.float32)
    for l in range(L):
        a, t = whole[:, l], parts[l]; lo, hi = np.percentile(a, [50, 98], axis=0); tl, th = np.percentile(t, [60, 99.3], axis=0); rng[l] = np.stack([lo, np.maximum(hi - lo, .02), tl, np.maximum(th - tl, .08)], 1)
        z = t - t.mean(0); z = (z / (np.linalg.norm(z, axis=0) + 1e-6)).T; p = umap.UMAP(n_neighbors=15, min_dist=.3, metric="cosine").fit_transform(z); order = np.argsort(p[:, 1])
        for r in range(rows): q = order[r * cols:(r + 1) * cols]; q = q[np.argsort(p[q, 0])]; slot[l, q] = r * cols + np.arange(len(q)) + (cols - len(q)) // 2
        print(name, l + 1, flush=True)
    slot.astype("<u4").tofile(f"{OUT}{name}_slot.bin"); rng.astype("<f4").tofile(f"{OUT}{name}_range.bin")
colours(np.concatenate(S["ef"]), OUT + "eyes_pca.bin"); colours(np.concatenate(S["rf"]), OUT + "photo_pca.bin"); colours(np.concatenate(S["tf"]), OUT + "words_pca.bin")
sheets(np.stack(S["ea"]), np.concatenate(S["ep"], 1), 74, "eyes"); sheets(np.stack(S["ra"]), np.concatenate(S["rp"], 1), 90, "photo"); sheets(np.stack(S["ta"]), np.concatenate(S["tp"], 1), 90, "words"); print("MAPS DONE", flush=True)
