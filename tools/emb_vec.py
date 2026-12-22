"""The 64 groceries as Qwen3-VL-Embedding sees them, without a graphics card: replaces the first 64 of the 67 vectors in assets/emb/shelf.bin (emb_map.py wrote them) and checks itself on the three space photos, which must come out as they were."""
import sys, time; sys.path.insert(0, "tools"); from emb_look import *
F = "assets/emb/shelf.bin"; old = np.fromfile(F, "<f2").reshape(-1, 2048).astype(np.float32); t = time.time()
for n, p in m.named_parameters():          # the same rounding as in the browser
    if p.ndim == 2 and "pos_embed" not in n: g = p.data.float().reshape(-1, 32); s = g.abs().amax(-1, keepdim=True).clamp_min(1e-7).half().float().clamp_min(1e-7); p.copy_(((g / s * 127).round() / 127 * s).reshape(p.shape).to(p.dtype))
see = lambda im: unit(run(img=im).last_hidden_state[0].float())[-1].numpy(); c = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
same = [c(see(photo(n, g)), old[64 + k]) for k, (n, g) in enumerate(GAZE.items())]; print("space photos against before", same, f"{time.time() - t:.0f}s", flush=True); assert min(same) > .995
for i in range(64): old[i] = see(crop(i)); print(i, f"{time.time() - t:.0f}s", flush=True) if i % 8 == 7 else None
old.astype("<f2").tofile(F); print("DONE", flush=True)
