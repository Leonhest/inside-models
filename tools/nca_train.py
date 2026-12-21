"""Train a neural cellular automaton to grow a picture from one cell and repair itself (Mordvintsev et al., "Growing Neural Cellular Automata").

80 x 80 cells, 16 numbers per cell. Every step each cell looks at its 3 x 3 neighbours and a small network (48 -> 128 -> 16) says how to change.
usage: nca_train.py NAME STEPS      continues from .local/nca/NAME.pt when it exists
"""
import sys, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torch.utils.checkpoint import checkpoint
from gentle import breathe
name, total = sys.argv[1], int(sys.argv[2]); dev = "cuda" if torch.cuda.is_available() else "mps"; G, CH, HID, B = 80, 16, 128, 8; CK = Path(f".local/nca/{name}.pt")
t = torch.tensor(np.asarray(Image.open(f".local/nca/{name}.png")), dtype=torch.float32, device=dev).permute(2, 0, 1)[None] / 255; t = torch.cat([t[:, :3] * t[:, 3:], t[:, 3:]], 1); assert t.shape == (1, 4, G, G)
torch.manual_seed(0); idn = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0.]]); sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1.]]) / 8
K = torch.stack([idn, sx, sx.T]).repeat(CH, 1, 1)[:, None].to(dev)
W1 = torch.nn.Conv2d(CH * 3, HID, 1).to(dev); W2 = torch.nn.Conv2d(HID, CH, 1, bias=False).to(dev); torch.nn.init.zeros_(W2.weight)
P = [*W1.parameters(), *W2.parameters()]; opt = torch.optim.Adam(P, 2e-3)
alive = lambda x: F.max_pool2d(x[:, 3:4], 3, 1, 1) > .1
def step(x, r=None):
    r = torch.rand(x.shape[0], 1, G, G, device=dev) if r is None else r
    a = alive(x); d = W2(F.relu(W1(F.conv2d(x, K, padding=1, groups=CH)))); x = x + d * (r < .5); return x * (a & alive(x))
def part(x, rs):      # a few steps at a time, worked out again on the way back: a tenth of the memory
    breathe()
    for r in rs: x = step(x, r)
    return x
seed = torch.zeros(1, CH, G, G, device=dev); seed[:, 3:, G // 2, G // 2] = 1; pool = seed.repeat(512, 1, 1, 1); at = 0; log = []
if CK.exists(): s = torch.load(CK, map_location=dev); W1.load_state_dict(s["w1"]); W2.load_state_dict(s["w2"]); opt.load_state_dict(s["opt"]); pool = s["pool"]; at = s["at"]; print("continuing at", at)
yy, xx = torch.meshgrid(torch.linspace(-1, 1, G, device=dev), torch.linspace(-1, 1, G, device=dev), indexing="ij"); err = lambda x: ((x[:, :4] - t) ** 2).mean((1, 2, 3)); t0 = time.time()
def save(): torch.save({"w1": W1.state_dict(), "w2": W2.state_dict(), "opt": opt.state_dict(), "pool": pool, "at": at}, CK)
while at < total:
    for g in opt.param_groups: g["lr"] = 2e-3 if at < total * .3 else 6e-4 if at < total * .7 else 2e-4
    i = torch.randperm(512, device=dev)[:B]; x = pool[i]; x = x[err(x).argsort(descending=True)]; x[:1] = seed
    if at > 400: c = torch.rand(3, 2, 1, 1, device=dev) - .5; r = torch.rand(3, 1, 1, device=dev) * .3 + .1; x[-3:] *= (((xx - c[:, 0]) ** 2 + (yy - c[:, 1]) ** 2) > r ** 2)[:, None]      # holes to repair
    n = int(np.random.randint(64, 97))
    for k in range(0, n, 8): r = torch.rand(min(8, n - k), B, 1, G, G, device=dev); x = part(x, r) if dev == "cuda" else checkpoint(part, x, r, use_reentrant=False, preserve_rng_state=False)
    loss = err(x).mean(); opt.zero_grad(); loss.backward()
    for p in P: p.grad /= p.grad.norm() + 1e-8
    opt.step(); breathe(); pool[i] = x.detach(); log.append(loss.item()); at += 1
    if at % 100 == 0: print(at, "error %.5f" % np.mean(log[-100:]), "%.2f s per round" % ((time.time() - t0) / len(log)), flush=True)
    if at % 250 == 0: save()
save()
if total >= 1000:
    with torch.no_grad():
        x = seed.clone(); rows = []
        for k in range(1501):
            if k == 600: x[:, :, :, 45:] = 0
            if k in (20, 50, 100, 300, 599, 600, 630, 700, 900, 1500): rows.append((x[0, :3].clamp(0, 1) + 0).permute(1, 2, 0).cpu().numpy()); print(k, "error %.5f" % err(x).item())
            x = step(x)
        Image.fromarray((np.concatenate(rows, 1) * 255).astype(np.uint8)).resize((2000, 200), Image.NEAREST).save(f".local/nca/{name}-check.png")
print("done")
