"""Trained automaton -> assets/nca/NAME.bin: 128x48 weights, 128 biases, 16x128 weights, 16 display scales, then a 20-step reference (every cell updating) for checking."""
import sys, numpy as np, torch, torch.nn.functional as F
name = sys.argv[1]; G, CH = 80, 16; s = torch.load(f".local/nca/{name}.pt", map_location="cpu"); a, b, c = s["w1"]["weight"], s["w1"]["bias"], s["w2"]["weight"]
idn = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0.]]); sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1.]]) / 8; K = torch.stack([idn, sx, sx.T]).repeat(CH, 1, 1)[:, None]; alive = lambda x: F.max_pool2d(x[:, 3:4], 3, 1, 1) > .1
def step(x, all_=False): p = alive(x); d = F.conv2d(F.relu(F.conv2d(F.conv2d(x, K, padding=1, groups=CH), a, b)), c); x = x + d * (1. if all_ else (torch.rand(1, 1, G, G) < .5)); return x * (p & alive(x))
with torch.no_grad():
    x = torch.zeros(1, CH, G, G); x[:, 3:, 40, 40] = 1; y = x.clone()
    for _ in range(300): x = step(x)
    for _ in range(20): y = step(y, True)
on = x[0, 3] > .1; scale = np.percentile(x[0][:, on].abs().numpy(), 97, axis=1)
np.concatenate([a.numpy().ravel(), b.numpy(), c.numpy().ravel(), scale, y[0].numpy().ravel()]).astype("<f4").tofile(f"assets/nca/{name}.bin"); print(name, s["at"], "rounds, living cells", int(on.sum()), "scale", scale.round(2))
