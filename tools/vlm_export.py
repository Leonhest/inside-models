"""Qwen3.5-0.8B -> assets/vlm/ for js/vlm.js. Every matrix becomes 8 bits a number, with a scale per 32 numbers; the rest stays f32.

Also writes what the original answers with the very same rounded weights (test.*), so the browser version can be checked number by number."""
import json, sys, numpy as np, torch
sys.path.insert(0, "tools"); import vlm_look as L
from safetensors import safe_open
torch.set_grad_enabled(False); OUT = "assets/vlm/"; f = safe_open(".local/qwen35/model.safetensors", "pt"); get = lambda n: f.get_tensor(n).float()
def pack(w):           # -> bytes, scales as f16, and the matrix those really stand for
    o, i = w.shape; g = w.reshape(o, i // 32, 32); s = g.abs().amax(-1, keepdim=True).clamp_min(1e-7).half().float().clamp_min(1e-7); q = (g / s * 127).round().clamp(-127, 127)
    return q.to(torch.int8).numpy().tobytes(), s[..., 0].half().numpy().tobytes(), (q / 127 * s).reshape(o, i)
state = {}
class File:
    def __init__(s): s.b, s.at, s.n = [], {}, 0
    def add(s, name, data): s.at[name] = s.n // 16; s.b.append(data); s.n += len(data); pad = -s.n % 16; s.b.append(b"\0" * pad); s.n += pad
    def mat(s, name, key, w=None): w0 = get(key) if w is None else w; a, b, r = pack(w0); s.add(name, a); s.add(name + "_s", b); state[key] = r
    def vec(s, name, v): s.add(name, v.contiguous().float().numpy().tobytes())
    def save(s, p): open(OUT + p, "wb").write(b"".join(s.b)); return s.at
meta = {}
# ---- the eyes. Both time slices see the same picture, so their two kernels add up to one.
V = "model.visual."; F = File(); pe = get(V + "patch_embed.proj.weight"); a, b, r = pack((pe[:, :, 0] + pe[:, :, 1]).reshape(768, 768)); F.add("pe", a); F.add("pe_s", b); half = r.reshape(768, 3, 1, 16, 16) / 2; state[V + "patch_embed.proj.weight"] = half.expand(-1, -1, 2, -1, -1).clone()
F.vec("pe_b", get(V + "patch_embed.proj.bias")); from transformers.vision_utils import get_vision_interpolation_indices_and_weights as interp
G = L.G * 2; i, w = interp(torch.tensor([[1, G, G]]), num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2); pos = (get(V + "pos_embed.weight")[i] * w[..., None]).sum(1); F.vec("pos", pos)
rc = torch.stack(torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij"), -1).reshape(L.G, 2, L.G, 2, 2).transpose(1, 2).reshape(-1, 2).float(); fr = 1 / 10000 ** (torch.arange(0, 32, 2) / 32); ang = (rc[..., None] * fr).flatten(1); F.vec("cos", ang.cos()); F.vec("sin", ang.sin())
F.vec("mn", get(V + "merger.norm.weight")); F.vec("mn_b", get(V + "merger.norm.bias"))
for k in (1, 2): F.mat(f"m{k}", f"{V}merger.linear_fc{k}.weight"); F.vec(f"m{k}_b", get(f"{V}merger.linear_fc{k}.bias"))
eyes = F
for l in range(12):
    F = File(); p = f"{V}blocks.{l}."
    for n, k in [("qkv", "attn.qkv"), ("o", "attn.proj"), ("up", "mlp.linear_fc1"), ("down", "mlp.linear_fc2")]: F.mat(n, p + k + ".weight"); F.vec(n + "_b", get(p + k + ".bias"))
    for k in (1, 2): F.vec(f"n{k}", get(f"{p}norm{k}.weight")); F.vec(f"n{k}_b", get(f"{p}norm{k}.bias"))
    meta["eye"] = F.save(f"v{l:02}.bin")
# ---- the language part
T = "model.language_model."
for l in range(24):
    F = File(); p = f"{T}layers.{l}."; F.vec("n1", 1 + get(p + "input_layernorm.weight")); F.vec("n2", 1 + get(p + "post_attention_layernorm.weight"))
    for n, k in [("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"), ("down", "mlp.down_proj")]: F.mat(n, p + k + ".weight")
    if l % 4 == 3:
        for n in "qkvo": F.mat(n, f"{p}self_attn.{n}_proj.weight")
        for n in "qk": F.vec(n + "n", 1 + get(f"{p}self_attn.{n}_norm.weight"))
        meta["look"] = F.save(f"t{l:02}.bin")
    else:
        a = p + "linear_attn."
        for n, k in [("qkv", "in_proj_qkv"), ("z", "in_proj_z"), ("a", "in_proj_a"), ("b", "in_proj_b"), ("o", "out_proj")]: F.mat(n, f"{a}{k}.weight")
        F.vec("conv", get(a + "conv1d.weight")[:, 0].T); F.vec("rate", get(a + "A_log").exp()); F.vec("bias", get(a + "dt_bias")); F.vec("gn", get(a + "norm.weight")); meta["memo"] = F.save(f"t{l:02}.bin")
E = get(T + "embed_tokens.weight"); R = []
for k in range(4): F = File(); a, b, r = pack(E[k * 62080:(k + 1) * 62080]); F.add("w", a); F.add("w_s", b); R.append(r); meta["words"] = F.save(f"e{k}.bin")
state[T + "embed_tokens.weight"] = torch.cat(R); eyes.vec("fin", 1 + get(T + "norm.weight"))

# ---- the original with these weights: colours for the 12 walls, and the numbers to check against
m = L.m; sd = dict(m.named_parameters()); miss = [k for k in state if k not in sd]; assert not miss, miss[:3]
for k, v in state.items(): sd[k].copy_(v)
H = [[] for _ in range(12)]; hooks = [b.register_forward_hook(lambda mod, i, o, l=l: H[l].append((o[0] if isinstance(o, tuple) else o).detach().reshape(-1, 768))) for l, b in enumerate(m.model.visual.blocks)]
def eye(img): return m.model.visual(L.patches(img), grid_thw=torch.tensor([[1, G, G]]))
pics = [L.picture(n) for n in ["moon", "spacewalk", "earth"] + [f"g{i}" for i in range(8)]]
for i in pics:     # each picture as it is, mirrored, and two closer crops: enough to know what an ordinary photo gives at every place
    for j in (i, L.ImageOps.mirror(i), i.resize((448, 448), box=(0, 0, 300, 300)), i.resize((448, 448), box=(148, 148, 448, 448))): eye(j)
prev = None
for l in range(12):  # three colours per wall: the main directions of what a patch has beyond the average patch at its place
    x = torch.stack(H[l]); usual = x.mean(0); r = (x - usual).reshape(-1, 768); size = r.norm(dim=1); ok = size < 2 * size.median(); _, _, Vh = torch.pca_lowrank(r[ok], 6, center=False, niter=6); B = Vh[:, :3]; P = r @ B; s = P[ok].std(0); B = B / s; P = P / s
    if prev is not None: U, _, W = torch.linalg.svd((P * ok[:, None]).T @ prev); B = B @ (U @ W); P = P @ (U @ W)
    prev = P * ok[:, None]; eyes.vec(f"col{l}", torch.cat([torch.cat([B, torch.zeros(768, 1)], 1), torch.cat([-(usual @ B), torch.zeros(784, 1)], 1)]))
meta["eyes"] = eyes.save("eyes.bin"); [h.remove() for h in hooks]
img = L.picture("moon"); ids = L.prompt("What is this?"); x = torch.tensor([ids]); o = m(input_ids=x, attention_mask=torch.ones_like(x), mm_token_type_ids=(x == 248056).int(), pixel_values=L.patches(img), image_grid_thw=torch.tensor([[1, G, G]]), output_hidden_states=True)
h = torch.stack([a[0] for a in o.hidden_states[:24]])                      # layers 0..23 going in, before the last one's norm
_, out, att = L.answer(img, "What is this?", 40); s = ids.index(248056); last = torch.stack([a[0, :, -1, s:s + 196].mean(0) for a in att[0] if a is not None])
img.save(OUT + "test.png"); test = {"see": eye(img).pooler_output if hasattr(eye(img), "pooler_output") else eye(img)[1], "hid": h, "logits": o.logits[0, -1], "look": last}; at = {}; n = 0
with open(OUT + "test.bin", "wb") as fh:
    for k, v in test.items(): v = torch.cat(list(v)) if isinstance(v, (tuple, list)) else v; at[k] = [n, list(v.shape)]; d = v.float().contiguous().numpy().tobytes(); fh.write(d); n += len(d)
json.dump({"at": meta, "test": {"at": at, "ids": ids, "out": out, "text": L.tk.decode(out)}}, open(OUT + "meta.json", "w")); print(L.tk.decode(out)); print(at)
for n, q in [("g3", "What product is this?"), ("g6", "Hvilket produkt er dette?"), ("spacewalk", "Describe this picture in one sentence.")]: print(n, "|", L.tk.decode(L.answer(L.picture(n), q, 40)[1]))
