"""Checks a links.bin from tools/links.py: everything a part gets from lies before it, everything it feeds after it, and the lists are full.
    python3 tools/links_check.py assets/live/links.bin 3072 12"""
import sys, numpy as np
p, M, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = M + H
b = np.fromfile(p, np.uint8).reshape(-1, 64, 3).astype(np.uint32); e = b[..., 0] | b[..., 1] << 8 | b[..., 2] << 16; ids, lev = e & 0x3ffff, e >> 18; n = len(e); blocks = n // S if n % S == 0 else None
part = np.arange(n); pb = part // S; head = part % S >= M
bad = 0; full = []
for lo, hi, before in ((0, 24, 1), (24, 32, 1), (32, 56, 0), (56, 64, 0)):
    i, l = ids[:, lo:hi], lev[:, lo:hi]; ib = i // S; ih = i % S >= M; on = l > 0
    want_head = lo in (24, 56); bad += int((on & (ih != want_head)).sum())
    # before: from an earlier block, or a head of the same block feeding a neuron; after: the other way round
    ok = np.where(before, (ib < pb[:, None]) | ((ib == pb[:, None]) & ih & ~head[:, None]), (ib > pb[:, None]) | ((ib == pb[:, None]) & ~ih & head[:, None])); bad += int((on & ~ok).sum())
    full.append(round(float(on.mean()), 3))
print(p, n, "parts", blocks, "blocks; wrong:", bad, "; share filled (into n, into h, out n, out h):", full)
k = S * (blocks // 2) + 100; print("block", blocks // 2 + 1, "neuron 101 gets most from:", [(int(x // S) + 1, "head" if x % S >= M else "neuron", int(x % S - (M if x % S >= M else 0)) + 1, int(v)) for x, v in zip(ids[k, :6], lev[k, :6])])
