"""Makes the 16-bit weight files half as large: 8-bit numbers with one 16-bit scale for every 64 of them. js/files.js turns them back into the same 16-bit files.

usage: pack8.py  -> assets/live/*.q.bin, assets/sig/*.q.bin, assets/sig/words/*.q.bin, assets/resnet/p*.q.bin, assets/alexnet/p*.q.bin
A file: how many parts, then rows and columns of each (no columns: small numbers kept in 16 bits), then the scales, the kept numbers and the 8-bit numbers.
"""
import json, os
import numpy as np
from pathlib import Path
os.chdir(Path(__file__).parent.parent); G, W, M, N = 64, 768, 3072, 256
def pack(raw, parts, to):
    scales, kept, small, back, at = [], [], [], [], 0
    for rows, cols in parts:
        n = rows * max(cols, 1); a = raw[at:at + n]; at += n
        if not cols: kept.append(a); back.append(a); continue
        f = a.reshape(rows, cols).astype("f4"); wide = -(-cols // G); f = np.pad(f, ((0, 0), (0, wide * G - cols))).reshape(rows, wide, G); s = (np.abs(f).max(-1) / 127).astype("<f2"); s[s == 0] = 6e-8
        q = np.clip(np.round(f / s[..., None].astype("f4")), -127, 127).astype("i1"); scales.append(s.ravel()); small.append(q.reshape(rows, -1)[:, :cols].ravel()); back.append((q * s[..., None].astype("f4")).reshape(rows, -1)[:, :cols].ravel())
    assert at == raw.size, (at, raw.size); head = np.array([len(parts), *sum(([r, c] for r, c in parts), [])], "<u4"); body = b"".join(x.tobytes() for x in (head, *scales, *kept, *small)); Path(to).write_bytes(body)
    b = np.concatenate(back).astype("f4"); r = raw.astype("f4"); return len(body), float(np.sqrt(((b - r) ** 2).sum() / (r ** 2).sum()))
BLOCK = [(W * 2, 0), (W, W), (W, 0), (W, W), (W, W), (W, 0), (W, W), (W * 4, 0), (M, W), (M, 0), (W, M), (W * 2, 0)]
def folder(d, embed):
    was = now = 0; worst = 0
    for f in ["embed", *[f"b{l:02d}" for l in range(12)]]:
        raw = np.fromfile(f"{d}{f}.bin", "<f2"); parts = embed if f == "embed" else BLOCK; left = raw.size - sum(r * max(c, 1) for r, c in parts); n, e = pack(raw, parts + ([(left, 0)] if left else []), f"{d}{f}.q.bin"); was += raw.nbytes; now += n; worst = max(worst, e)
    print(d, round(was / 1e6), "->", round(now / 1e6), "MB, off by", round(worst * 100, 2), "%")
folder("assets/live/", [(W, W)])
folder("assets/sig/", [(W, W), (W, 0), (196 * W, 0), (W * 2, 0), (W, W), (W, 0), (W, W), (W, 0), (W, W), (W, 0), (W * 2, 0), (M, W), (M, 0), (W, M), (W, 0), (W, 0)])
folder("assets/sig/words/", [(64 * W, 0), (W * 2, 0), (W, W), (W, 0)])
def pieces(d, keep, size=4e6):
    raw = np.fromfile(d + "model.bin", "<f2"); at = 0; todo = []; meta = json.load(open(d + "meta.json"))
    for l in meta["layers"]:
        o, i, k = (l[1:4] if isinstance(l[0], str) else l[:3]); cols, step = i * k * k, max(1, int(size // (i * k * k)))
        if o * cols < keep: todo.append((o * cols + o, 0)); continue      # the early layers are small and matter most: they stay in 16 bits
        for r in range(0, o, step): todo.append((min(step, o - r), cols))
        todo.append((o, 0))
    files, n, room = [[]], 0, 0
    for p in todo:
        s = p[0] * max(p[1], 2)
        if files[-1] and room + s > size * 1.2: files.append([]); room = 0
        files[-1].append(p); room += s
    now = worst = 0
    for f in Path(d).glob("p*.q.bin"): f.unlink()
    for j, parts in enumerate(files): m = sum(r * max(c, 1) for r, c in parts); a, e = pack(raw[at:at + m], parts, f"{d}p{j:02d}.q.bin"); at += m; now += a; worst = max(worst, e)
    assert at == raw.size; meta["files"] = len(files); json.dump(meta, open(d + "meta.json", "w"), separators=(",", ":")); print(d, round(raw.nbytes / 1e6), "->", round(now / 1e6), "MB in", len(files), "files, off by", round(worst * 100, 2), "%")
pieces("assets/resnet/", 3e5); pieces("assets/alexnet/", 9e5)
