"""ResNet-50 (torchvision, IMAGENET1K_V1) -> assets/resnet/. Batch norm is folded into the convolutions. Run with a Python that has torchvision.

model.bin   16-bit weights: per layer, weights (out, in, k, k) then biases; layer order in meta.json
meta.json   layers, class names, and per block channel the level that counts as bright (98th percentile over pictures we have)
test.bin    one picture (3, 224, 224) and the reference scores, for ?test
"""
import json, numpy as np, torch
from pathlib import Path
from PIL import Image
from torchvision.models import resnet50
from torchvision.models._meta import _IMAGENET_CATEGORIES as NAMES
m = resnet50(); m.load_state_dict(torch.load(".local/resnet/resnet50-0676ba61.pth", weights_only=True)); m.eval(); OUT = Path("assets/resnet"); layers, blob = [], []
def add(name, c, bn): s = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach(); w = c.weight.detach() * s[:, None, None, None]; b = bn.bias.detach() - bn.running_mean * s; layers.append([name, *w.shape[:3], c.stride[0]]); blob.extend([w.flatten(), b])
add("stem", m.conv1, m.bn1); blocks = []
for i, st in enumerate([m.layer1, m.layer2, m.layer3, m.layer4]):
    for j, b in enumerate(st):
        for k in (1, 2, 3): add(f"{len(blocks)}.{k}", getattr(b, f"conv{k}"), getattr(b, f"bn{k}"))
        if b.downsample is not None: add(f"{len(blocks)}.s", *b.downsample)
        blocks.append(b)
layers.append(["fc", 1000, 2048, 1, 1]); blob.extend([m.fc.weight.detach().flatten(), m.fc.bias.detach()]); torch.cat(blob).numpy().astype("<f2").tofile(OUT / "model.bin")
def square(p, crop=None): q = Image.open(p).convert("RGB"); q = q.crop(crop) if crop else q; c = min(q.size); x, y = (q.width - c) // 2, (q.height - c) // 2; return np.asarray(q.crop((x, y, x + c, y + c)).resize((224, 224), Image.LANCZOS))
rs = np.random.default_rng(0); P = [square(f) for d in sorted(Path(".local/crops").iterdir()) for f in rs.permutation(sorted(d.glob("*.jpg")))[:12]]
for n in ("moon", "spacewalk", "earth"):
    q = Image.open(f"assets/{n}/photo.jpg").convert("RGB"); P.append(square(f"assets/{n}/photo.jpg"))
    for _ in range(47): s = int(rs.uniform(.25, .9) * min(q.size)); x, y = rs.integers(0, q.width - s), rs.integers(0, q.height - s); P.append(square(f"assets/{n}/photo.jpg", (x, y, x + s, y + s)))
X = ((torch.tensor(np.stack(P)).permute(0, 3, 1, 2) / 255. - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]).float(); got = [[] for _ in blocks]
for i, b in enumerate(blocks): b.register_forward_hook(lambda _, __, y, i=i: got[i].append(y.flatten(2).quantile(.98, 2) if y.shape[2] < 56 else y[:, :, ::2, ::2].flatten(2).quantile(.98, 2)))
with torch.inference_mode(): Y = torch.cat([m(X[k:k + 16]) for k in range(0, len(X), 16)])
level = [torch.cat(g).quantile(.9, 0).clamp(min=.05) for g in got]; level = [torch.maximum(l, l.median() * .3) for l in level]
(OUT / "meta.json").write_text(json.dumps({"layers": layers, "names": NAMES, "level": [[round(v, 3) for v in l.tolist()] for l in level]})); t = len(P) - 144; torch.cat([X[t].flatten(), Y[t]]).numpy().astype("<f4").tofile(OUT / "test.bin")
for k in (t, t + 48, t + 96, 0, 20, 40): print([(NAMES[i], round(float(Y[k].softmax(0)[i]), 3)) for i in Y[k].topk(3).indices])
print(len(P), "pictures", (OUT / "model.bin").stat().st_size, "bytes")
