"""Where each SigLIP 2 neuron sits on its sheet and how strong its usual and top response is (as live_map.py does for DINOv3), for the eyes and for the words."""
import glob, time, numpy as np, torch, umap
from PIL import Image
from scipy.optimize import linear_sum_assignment
from transformers import AutoModel, AutoTokenizer
torch.set_num_threads(4); torch.set_grad_enabled(False); P = ".local/siglip2"; m = AutoModel.from_pretrained(P).eval(); tk = AutoTokenizer.from_pretrained(P); box = []
act = lambda a, b, o: box.append(torch.nn.functional.gelu(o, approximate="tanh").numpy().astype(np.float32))
def layout(whole, parts, out):
    gy, gx = np.mgrid[0:48, 0:64]; grid = np.stack([gx.ravel() / 63, gy.ravel() / 47], 1); slot = np.zeros((12, 3072), np.uint32); rng = np.zeros((12, 3072, 4), np.float32)
    for l in range(12):
        t0 = time.time(); a, t = np.concatenate(whole[l]), np.concatenate(parts[l]); lo, hi = np.percentile(a, [50, 98], axis=0); tl, th = np.percentile(t, [60, 99.3], axis=0); rng[l] = np.stack([lo, np.maximum(hi - lo, .03), tl, np.maximum(th - tl, .15)], 1)
        z = t - t.mean(0); z = (z / (np.linalg.norm(z, axis=0) + 1e-6)).T; p = umap.UMAP(n_neighbors=15, min_dist=.3, metric="cosine", random_state=1).fit_transform(z)
        r = np.stack([np.argsort(np.argsort(p[:, k])) for k in (0, 1)], 1) / 3071; q = (p - np.percentile(p, 1, 0)) / (np.percentile(p, 99, 0) - np.percentile(p, 1, 0)); q = .5 * r + .5 * np.clip(q, 0, 1)
        _, g = linear_sum_assignment(((q[:, None] - grid[None]) ** 2).sum(-1)); slot[l] = g; print(out, l + 1, "%.0fs" % (time.time() - t0), flush=True)
    slot.astype("<u4").tofile(out + "slot.bin"); rng.astype("<f4").tofile(out + "range.bin")
def pca(last, out): mu = last.mean(0); _, _, vt = np.linalg.svd(last[np.random.default_rng(0).choice(len(last), min(len(last), 8000), replace=False)] - mu, full_matrices=False); pc = (last - mu) @ vt[:3].T; np.concatenate([mu, (vt[:3] / pc.std(0)[:, None]).ravel()]).astype("<f4").tofile(out + "pca.bin")
# ---- the eyes, on the same pictures as DINOv3
rs = np.random.default_rng(0); hooks = [l.mlp.fc1.register_forward_hook(act) for l in m.vision_model.encoder.layers]; crops = []
for f in sorted(glob.glob(".local/ref/*")):
    im = Image.open(f).convert("RGB"); w, h = im.size
    for k in range(4): s = int(min(w, h) * (1 if k == 0 else rs.uniform(.35, .9))); x, y = rs.integers(0, w - s + 1), rs.integers(0, h - s + 1); crops.append(np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BICUBIC)))
X = (np.stack(crops) / 127.5 - 1).transpose(0, 3, 1, 2).astype(np.float32); print(len(X), "crops"); pick = np.stack([rs.choice(196, 24, replace=False) for _ in X]); A, B, last = [[] for _ in range(12)], [[] for _ in range(12)], []
for i in range(0, len(X), 8):
    box.clear(); last.append(m.vision_model(torch.tensor(X[i:i + 8])).last_hidden_state.numpy())
    for l in range(12): A[l].append(box[l].mean(1)); B[l].append(np.take_along_axis(box[l], pick[i:i + 8, :, None], 1).reshape(-1, 3072))
pca(np.concatenate(last).reshape(-1, 768), "assets/sig/"); layout(A, B, "assets/sig/"); [h.remove() for h in hooks]
# ---- the words, on short captions
things = "astronaut,visor,boot,flag,shadow,footprint,rocket,moon,earth,ocean,cloud,storm,desert,sky,star,planet,satellite,glove,helmet,camera,milk carton,bottle,chocolate bar,brown cheese,bread,butter,ice cream,washing powder,peanut butter,juice,banana,apple,tomato,fish,meat,egg,coffee,tea,beer,hand,face,eye,hair,arm,child,man,woman,old man,baby,crowd,dog,cat,horse,cow,bird,sheep,bear,fox,insect,butterfly,tree,flower,grass,forest,mountain,river,lake,beach,island,snow,ice,rain,fire,smoke,house,church,castle,bridge,road,street,city,village,window,door,roof,car,bus,train,bicycle,boat,ship,airplane,helicopter,truck,table,chair,bed,lamp,book,phone,computer,screen,keyboard,clock,key,bag,shoe,shirt,hat,dress,jacket,glasses,ring,ball,guitar,piano,drum,painting,statue,map,sign,text,number,logo,label,barcode,price tag,receipt,shopping cart,conveyor belt,shelf,store,kitchen,bathroom,office,school,hospital,factory,farm,garden,park,stadium,museum,library,tunnel,tower,wall,fence,stone,sand,water,metal,wood,glass,plastic,paper,fabric,gold,silver".split(",")
how = ["a photo of a {}", "a red {}", "a small {} on a table", "two {}s in the rain", "a drawing of a {}", "a blurry {} at night"]; T = [f"this is {h.format(x)}." for x in things for h in how]; print(len(T), "captions"); hooks = [l.mlp.fc1.register_forward_hook(act) for l in m.text_model.encoder.layers]; A, B, last = [[] for _ in range(12)], [[] for _ in range(12)], []
for i in range(0, len(T), 16):
    ids = torch.tensor(tk(T[i:i + 16], padding="max_length", max_length=64, truncation=True).input_ids); real = (ids != 0).numpy(); box.clear(); last.append(m.text_model(input_ids=ids).last_hidden_state.numpy()[real])
    for l in range(12): A[l].append(box[l][:, -1]); B[l].append(box[l][real][::2])
pca(np.concatenate(last), "assets/sig/words/"); layout(A, B, "assets/sig/words/")
print("MAPS DONE")
