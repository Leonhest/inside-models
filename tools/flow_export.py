"""Trained flow network -> assets/flow/model.bin: 128x2 frequencies, then input, 4 middle and output layers (weights row by row, then biases), then 64 reference answers (inputs and outputs) for checking."""
import numpy as np, torch
from flow_train import Net
s = torch.load(".local/flow/model.pt", map_location="cpu"); n = Net(s["n"]); n.load_state_dict(s["ema"]); n.eval(); o = [n.freq.flatten()]
for l in [n.inp, *n.mid, n.out]: o += [l.weight.flatten(), l.bias]
x = torch.randn(64, 5); t = torch.linspace(0, 1, 64); c = torch.arange(64) % s["n"]
with torch.no_grad(): y = n(x, t, c)
o += [x.flatten(), t, c.float(), y.flatten()]; b = torch.cat([v.detach() for v in o]).numpy().astype("<f4"); b.tofile("assets/flow/model.bin"); print(s["at"], "rounds", b.nbytes, "bytes", sum(p.numel() for p in n.parameters()), "weights")
