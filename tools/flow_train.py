"""Train one small flow matching network on four pictures (Lipman et al., "Flow Matching for Generative Modeling").

A sample is a dot: x, y, red, green, blue. It starts as noise; the network says which way it should move at time t. Batches: t in 0-1, point (1-t) noise + t data, answer data - noise.
usage: flow_train.py STEPS      continues from .local/flow/model.pt when it exists
"""
import sys, time, math, copy, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
from gentle import breathe
total = int(sys.argv[1]) if len(sys.argv) > 1 else 0; dev = "cuda" if torch.cuda.is_available() else "mps"; WID, FREQ, B = 384, 128, 8192; CK = Path(".local/flow/model.pt"); torch.manual_seed(0); np.random.seed(0)
def pictures(): return [(a[..., :3] / 255, a[..., 3] > 127) for a in (np.asarray(Image.open(f".local/flow/{n}.png")) for n in ("earth", "spacewalk", "moon", "groceries"))]
class Net(torch.nn.Module):
    def __init__(s, n):
        super().__init__(); s.register_buffer("freq", torch.randn(FREQ, 2) * torch.exp(torch.rand(FREQ, 1) * math.log(8 / .3) + math.log(.3)))
        s.inp = torch.nn.Linear(FREQ * 2 + 5 + 16 + n, WID); s.mid = torch.nn.ModuleList(torch.nn.Linear(WID, WID) for _ in range(4)); s.out = torch.nn.Linear(WID, 5); s.n = n; torch.nn.init.zeros_(s.out.weight); torch.nn.init.zeros_(s.out.bias)
    def feats(s, x, t, c): p = x[:, :2] @ s.freq.T * 2 * math.pi; q = t[:, None] * math.pi * torch.arange(1, 9, device=x.device); return torch.cat([p.sin(), p.cos(), x, q.sin(), q.cos(), F.one_hot(c, s.n).float()], 1)
    def forward(s, x, t, c):
        h = s.inp(s.feats(x, t, c))
        for l in s.mid: h = h + l(F.silu(h))
        return s.out(F.silu(h))
if __name__ == "__main__":
    data = []
    for im, mask in pictures():
        ys, xs = np.where(mask); S = im.shape[0]; data.append((torch.tensor(np.stack([xs, ys], 1), dtype=torch.float32, device=dev), torch.tensor(im[ys, xs] * 2 - 1, dtype=torch.float32, device=dev), S))
    net = Net(len(data)).to(dev); ema = copy.deepcopy(net); opt = torch.optim.Adam(net.parameters(), 1e-3); at = 0; log = []
    if CK.exists(): s = torch.load(CK, map_location=dev); net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); at = s["at"]; print("continuing at", at)
    save = lambda: torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "at": at, "n": len(data)}, CK); t0 = time.time(); n0 = at
    while at < total:
        for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (at + 1) / 500) * (.02 + .98 * .5 * (1 + math.cos(math.pi * at / total)))
        xs, cs = [], []
        for k, (p, c, S) in enumerate(data): i = torch.randint(len(p), (B // len(data),), device=dev); q = ((p[i] + torch.rand(len(i), 2, device=dev)) / S * 2 - 1) * 1.7; xs.append(torch.cat([q[:, :1], -q[:, 1:], c[i]], 1)); cs.append(torch.full((len(i),), k, device=dev))
        x1, c = torch.cat(xs), torch.cat(cs); x0 = torch.randn_like(x1); t = torch.rand(len(x1), device=dev); t = torch.where(torch.rand_like(t) < .4, 1 - .25 * t, t); xt = x0 + (x1 - x0) * t[:, None]      # extra practice near the end, where the detail is
        loss = F.mse_loss(net(xt, t, c), x1 - x0); opt.zero_grad(); loss.backward(); opt.step(); breathe(); at += 1; log.append(loss.detach())
        with torch.no_grad():
            d = min(.9995, (at + 1) / (at + 10))
            for a, b in zip(ema.parameters(), net.parameters()): a.lerp_(b, 1 - d)
        if at % 1000 == 0: print(at, "error %.4f" % torch.stack(log[-1000:]).mean().item(), "%.3f s per round" % ((time.time() - t0) / (at - n0)), flush=True)
        if at % 2000 == 0: save()
    save(); tiles = []
    with torch.no_grad():
        for k in range(len(data)):
            x = torch.randn(60000, 5, device=dev); c = torch.full((len(x),), k, device=dev)
            for i in range(50): x = x + ema(x, torch.full((len(x),), i / 50, device=dev), c) / 50
            x = x.cpu().numpy(); im = np.zeros((600, 600, 3), np.uint8); px = np.clip((x[:, 0] / 2.2 + 1) * 300, 0, 599).astype(int); py = np.clip((1 - x[:, 1] / 2.2) * 300, 0, 599).astype(int); im[py, px] = np.clip((x[:, 2:] + 1) * 127.5, 0, 255); tiles.append(im)
    Image.fromarray(np.concatenate(tiles, 1)).save(".local/flow/check.png"); print("done")
