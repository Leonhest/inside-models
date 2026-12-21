"""The 64 grocery crops as DINOv3 and SigLIP 2 see them: one vector each, a flat map, and how often the nearest neighbour is the same product. Also the plain words a search is compared with."""
import json, numpy as np, torch, umap
from PIL import Image
from transformers import AutoModel, AutoTokenizer
torch.set_grad_enabled(False); torch.set_num_threads(4); A = "assets/sig/"
S = AutoModel.from_pretrained(".local/siglip2").eval(); tk = AutoTokenizer.from_pretrained(".local/siglip2"); D = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True).eval()
sh = Image.open("assets/groceries/photo.jpg").convert("RGB"); s = sh.width // 8; X = np.stack([np.asarray(sh.crop((i % 8 * s, i // 8 * s, i % 8 * s + s, i // 8 * s + s)).resize((224, 224), Image.BICUBIC)) for i in range(64)]) / 255
sh.resize((1024, 1024), Image.LANCZOS).save(A + "shelf.jpg", quality=90); unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); T = lambda x: torch.tensor(x.transpose(0, 3, 1, 2), dtype=torch.float32)
F = {"dino": D(T((X - [.485, .456, .406]) / [.229, .224, .225])).last_hidden_state[:, 0].numpy(), "siglip": S.vision_model(T(X * 2 - 1)).pooler_output.numpy()}
SHELF = {"Milk": [48, 15, 29, 34, 43, 53, 54, 59], "Oat drink": [51, 2, 6, 16, 25, 44, 55, 56], "Ice pops": [21, 12, 20, 30, 35, 38, 47, 49], "Washing powder": [27, 3, 4, 8, 14, 18, 22, 41], "Peanut butter": [31, 0, 9, 19, 23, 26, 42, 60], "Margarine": [13, 5, 10, 24, 33, 57, 62, 63], "Chocolate": [45, 7, 28, 36, 39, 52, 58, 61], "Brown cheese": [17, 1, 11, 32, 37, 40, 46, 50]}
lab = np.zeros(64, int); names = list(SHELF)
for k, n in enumerate(names): lab[SHELF[n]] = k
out = {"names": names, "label": lab.tolist()}
for n, f in F.items():
    f = unit(f); C = f @ f.T; np.fill_diagonal(C, -9); o = np.argsort(-C, 1); p = umap.UMAP(n_neighbors=8, min_dist=.6, spread=1.2, metric="cosine", random_state=3).fit_transform(f); p = (p - p.min(0)) / (p.max(0) - p.min(0))
    p = .6 * np.stack([np.argsort(np.argsort(p[:, k])) for k in (0, 1)], 1) / 63 + .4 * p
    for _ in range(3000):      # push crops apart, along the shorter way, until none cover each other
        d = p[:, None] - p[None] + 1e-6 * np.sign(np.arange(64)[:, None, None] - np.arange(64)[None, :, None]); a = np.abs(d) + np.eye(64)[..., None] * 9; over = np.clip(.113 - a.max(-1), 0, None); ax = a.argmax(-1)
        if over.max() < .002: break
        push = np.zeros((64, 64, 2)); np.put_along_axis(push, ax[..., None], (over * np.sign(np.take_along_axis(d, ax[..., None], 2)[..., 0]))[..., None], 2); p = np.clip(p + push.sum(1) * .25, 0, 1)
    r = over
    out[n] = {"at": p.round(4).tolist(), "near": float((lab[o[:, 0]] == lab).mean()), "top7": float((lab[o[:, :7]] == lab[:, None]).mean())}; print(n, out[n]["near"], out[n]["top7"], float(r.max()))
    f.astype("<f2").tofile(f"{A}shelf_{n}.bin")
REF = "a person,an object,the background,a wall,the floor,the sky,water,a plant,an animal,a building,a vehicle,a table,food,clothing,metal,plastic,paper,a machine,a light,a shape,a color,a texture,a tool,nothing".split(",")
def words(W): r = S.get_text_features(input_ids=torch.tensor(tk([f"this is a photo of {w}." for w in W], padding="max_length", max_length=64, truncation=True).input_ids)); return unit((r if torch.is_tensor(r) else r.pooler_output).numpy())
R = words(REF); R.astype("<f4").tofile(A + "plain.bin"); out["scale"], out["bias"] = float(S.logit_scale.exp()), float(S.logit_bias); json.dump(out, open(A + "shelf.json", "w"))
# does the find test separate what is there from what is not?
hd = S.vision_model.head
def where(im): H = S.vision_model(T((np.asarray(im.resize((224, 224), Image.BICUBIC))[None] / 127.5 - 1))).last_hidden_state[0]; a = hd.attention.out_proj(H @ hd.attention.in_proj_weight[1536:].T + hd.attention.in_proj_bias[1536:]); return unit((a + hd.mlp(hd.layernorm(a))).numpy())
ph = lambda n, g: (lambda i: i.crop([round(v * i.width) for v in (g[0] - g[2] / 2, g[1] - g[2] / 2, g[0] + g[2] / 2, g[1] + g[2] / 2)]))(Image.open(f"assets/{n}/photo.jpg").convert("RGB"))
TRY = {"moon": ((.52, .31, .6), "a visor,a boot,the american flag,a shadow,moon dust,black sky,a backpack,gloves,a footprint", "a dog,milk,a car,a tree,chocolate,the ocean"), "spacewalk": ((.5, .5, 1), "the ocean,clouds,an astronaut,black sky,a helmet,a boot", "a dog,milk,a car,a tree,a conveyor belt,a footprint"), "earth": ((.5, .5, 1), "africa,the sahara desert,clouds,the ocean,antarctica,black sky,madagascar", "a dog,milk,a car,a hand,chocolate,a boot")}
for n, (g, yes, no) in TRY.items():
    q = where(ph(n, g)); base = (q @ R.T).mean(1)
    for kind, W in (("yes", yes), ("no", no)):
        W = W.split(","); V = q @ words(W).T - base[:, None]; print(n, kind, [(w, round(float(V[:, j].max()), 3), divmod(int(V[:, j].argmax()), 14)) for j, w in enumerate(W)])
