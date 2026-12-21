"""AlexNet as PyTorch ships it (one column, ImageNet-1K) -> assets/alexnet/ for js/alexnet.js.

usage: python tools/alexnet.py
model.bin   16-bit weights, layer order in meta.json: weights (out, in, k, k) then biases. The inputs of the first full layer are sorted as place * 256 + feature
meta.json   layers, and per feature the level that counts as bright (98th percentile over pictures we have)
test.bin    one picture (3, 224, 224), the reference scores, and for the best name how much each of the 6 x 6 places pushed it
"""
import json, os, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
CONV = [("0", 4, 2), ("3", 1, 2), ("6", 1, 1), ("8", 1, 1), ("10", 1, 1)]; FULL = ["1", "4", "6"]
class AlexNet:
    def __init__(s, dev="cpu"): s.w = {k: v.detach().to(dev) for k, v in torch.load(".local/alexnet/alexnet-owt-7be5be79.pth", weights_only=True).items()}
    def convs(s, x):        # the five blocks that still know where in the photo they look
        for l, (n, st, p) in enumerate(CONV):
            if l in (1, 2): x = F.max_pool2d(x, 3, 2)
            x = F.relu(F.conv2d(x, s.w[f"features.{n}.weight"], s.w[f"features.{n}.bias"], st, p)); yield x
    def pool(s, x): return F.max_pool2d(x, 3, 2)
    def full(s, x):         # the three that see the whole photo at once
        x = x.flatten(1)
        for n in FULL: x = F.linear(x, s.w[f"classifier.{n}.weight"], s.w[f"classifier.{n}.bias"]); x = F.relu(x) if n != "6" else x; yield x
    def all(s, x): c = list(s.convs(x)); return c + list(s.full(s.pool(c[-1])))
def export():
    from PIL import Image
    torch.set_num_threads(4); m = AlexNet(); OUT = Path("assets/alexnet"); OUT.mkdir(exist_ok=True); layers, blob = [], []
    for n, st, p in CONV: w = m.w[f"features.{n}.weight"]; layers.append([*w.shape[:3], st, p]); blob += [w.flatten(), m.w[f"features.{n}.bias"]]
    for n in FULL: w = m.w[f"classifier.{n}.weight"]; w = w.reshape(4096, 256, 36).transpose(1, 2).reshape(4096, 9216) if n == "1" else w; layers.append([*w.shape, 1, 1, 0]); blob += [w.flatten(), m.w[f"classifier.{n}.bias"]]
    b = torch.cat(blob); assert b.abs().max() < 6e4; b.numpy().astype("<f2").tofile(OUT / "model.bin")
    def square(p, crop=None): q = Image.open(p).convert("RGB"); q = q.crop(crop) if crop else q; c = min(q.size); x, y = (q.width - c) // 2, (q.height - c) // 2; return np.asarray(q.crop((x, y, x + c, y + c)).resize((224, 224), Image.LANCZOS))
    rs = np.random.default_rng(0); P = [square(f) for d in sorted(Path(".local/crops").iterdir()) for f in rs.permutation(sorted(d.glob("*.jpg")))[:12]]
    for n in ("moon", "spacewalk", "earth"):
        q = Image.open(f"assets/{n}/photo.jpg").convert("RGB"); P.append(square(f"assets/{n}/photo.jpg"))
        for _ in range(47): s = int(rs.uniform(.25, .9) * min(q.size)); x, y = rs.integers(0, q.width - s), rs.integers(0, q.height - s); P.append(square(f"assets/{n}/photo.jpg", (x, y, x + s, y + s)))
    X = ((torch.tensor(np.stack(P)).permute(0, 3, 1, 2) / 255. - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]).float(); got = [[] for _ in range(8)]
    for k in range(0, len(X), 16):
        for l, y in enumerate(m.all(X[k:k + 16])): got[l].append(y.flatten(2).quantile(.98, 2) if y.dim() == 4 else y)
    Y = torch.cat(got[7]); level = [torch.cat(g).quantile(.9 if l < 5 else .97, 0).clamp(min=.05) for l, g in enumerate(got)]; level = [torch.maximum(l, l.median() * .3) for l in level]
    names = json.load(open("assets/resnet/meta.json"))["names"]; (OUT / "meta.json").write_text(json.dumps({"layers": layers, "names": names, "level": [[round(v, 3) for v in l.tolist()] for l in level]})); t = len(P) - 144
    with torch.enable_grad(): c = m.pool(list(m.convs(X[t:t + 1]))[-1]).detach().requires_grad_(); y = list(m.full(c))[-1]; best = int(y[0].argmax()); y[0, best].backward(); push = (c.grad * c).sum(1).flatten().detach()
    torch.cat([X[t].flatten(), Y[t], push]).numpy().astype("<f4").tofile(OUT / "test.bin")
    for k in (t, t + 48, t + 96, 0, 20, 40): print([(names[i], round(float(Y[k].softmax(0)[i]), 3)) for i in Y[k].topk(3).indices])
    print(len(P), "pictures", (OUT / "model.bin").stat().st_size, "bytes; off", [round(float((y == 0).float().mean()), 2) for y in m.all(X[t:t + 1])])
if __name__ == "__main__": export()
