"""Qwen3-VL-Embedding 2B -> assets/emb/ for js/embed.js. 8 bits a number with a scale per 32 numbers; word rows in pieces of 1024 so only the needed ones are fetched.
Then the original runs with the very same rounded weights: test.* to check the browser against."""
import os, sys, time; sys.path.insert(0, "tools"); from emb_look import *
OUT = "assets/emb/"; os.makedirs(OUT + "words", exist_ok=True); sd = dict(m.named_parameters()); get = lambda n: sd[n].data.float()
class File:
    def __init__(s): s.b, s.at, s.n = [], {}, 0
    def add(s, name, d): s.at[name] = s.n // 16; s.b.append(d); s.n += len(d); p = -s.n % 16; s.b.append(b"\0" * p); s.n += p
    def vec(s, name, v): s.add(name, v.contiguous().float().numpy().tobytes())
    def m8(s, name, key, w=None):
        w = get(key) if w is None else w; o, i = w.shape; g = w.reshape(o, i // 32, 32); c = g.abs().amax(-1, keepdim=True).clamp_min(1e-7).half().float().clamp_min(1e-7); q = (g / c * 127).round().clamp(-127, 127); s.add(name, q.to(torch.int8).numpy().tobytes()); s.add(name + "_s", c[..., 0].half().numpy().tobytes()); r = (q / 127 * c).reshape(o, i)
        if key: sd[key].copy_(r)
        return r
    def save(s, p): open(OUT + p, "wb").write(b"".join(s.b)); return s.at
meta = {}; V = "visual."; F = File(); pe = get(V + "patch_embed.proj.weight"); r = F.m8("pe", None, (pe[:, :, 0] + pe[:, :, 1]).reshape(1024, 768)); sd[V + "patch_embed.proj.weight"].copy_((r.reshape(1024, 3, 1, 16, 16) / 2).expand(-1, -1, 2, -1, -1)); F.vec("pe_b", get(V + "patch_embed.proj.bias"))
from transformers.vision_utils import get_vision_interpolation_indices_and_weights as interp
D = G * 2; i, w = interp(torch.tensor([[1, D, D]]), num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2); F.vec("pos", (get(V + "pos_embed.weight")[i] * w[..., None]).sum(1))
rc = torch.stack(torch.meshgrid(torch.arange(D), torch.arange(D), indexing="ij"), -1).reshape(G, 2, G, 2, 2).transpose(1, 2).reshape(-1, 2).float(); ang = (rc[..., None] * (1 / 10000 ** (torch.arange(0, 32, 2) / 32))).flatten(1); F.vec("cos", ang.cos()); F.vec("sin", ang.sin())
for k, p in enumerate([V + "merger."] + [f"{V}deepstack_merger_list.{j}." for j in range(3)]):
    for n in ("weight", "bias"): F.vec(f"g{k}n" + ("_b" if n == "bias" else ""), get(p + "norm." + n))
    for c in (1, 2): F.m8(f"g{k}f{c}", f"{p}linear_fc{c}.weight"); F.vec(f"g{k}f{c}_b", get(f"{p}linear_fc{c}.bias"))
F.vec("fin", get("language_model.norm.weight")); eyes = F
for l in range(24):
    F = File(); p = f"{V}blocks.{l}."
    for n, k in [("qkv", "attn.qkv"), ("o", "attn.proj"), ("up", "mlp.linear_fc1"), ("down", "mlp.linear_fc2")]: F.m8(n, p + k + ".weight"); F.vec(n + "_b", get(p + k + ".bias"))
    for k in (1, 2): F.vec(f"n{k}", get(f"{p}norm{k}.weight")); F.vec(f"n{k}_b", get(f"{p}norm{k}.bias"))
    meta["eye"] = F.save(f"v{l:02}.bin")
for l in range(28):
    F = File(); p = f"language_model.layers.{l}."; F.vec("n1", get(p + "input_layernorm.weight")); F.vec("n2", get(p + "post_attention_layernorm.weight"))
    for n in "qkvo": F.m8(n, f"{p}self_attn.{n}_proj.weight")
    for n in "qk": F.vec(n + "n", get(f"{p}self_attn.{n}_norm.weight"))
    for n in ("gate", "up", "down"): F.m8(n, f"{p}mlp.{n}_proj.weight")
    meta["read"] = F.save(f"t{l:02}.bin")
E = sd["language_model.embed_tokens.weight"].data
for k in range(0, len(E), 1024): F = File(); F.m8("w", None, E[k:k + 1024].float()); F.save(f"words/{k // 1024:03}.bin")
for k in range(0, len(E), 8192): g = E[k:k + 8192].float().reshape(-1, 64, 32); c = g.abs().amax(-1, keepdim=True).clamp_min(1e-7).half().float().clamp_min(1e-7); E[k:k + 8192] = ((g / c * 127).round() / 127 * c).reshape(-1, 2048)
v = json.load(open(P + "/vocab.json")); lst = [None] * 151936
for a, b in v.items(): lst[b] = a
json.dump({"list": lst, "merges": [x for x in open(P + "/merges.txt").read().split("\n") if x and not x.startswith("#version")], "photo": ids(), "head": ids("\0")[:ids("\0").index(tk.encode("\0")[0])], "tail": ids("\0")[ids("\0").index(tk.encode("\0")[0]) + 1:]}, open(OUT + "vocab.json", "w")); json.dump({"at": meta, "eyes": eyes.at}, open(OUT + "meta.json", "w")); eyes.save("eyes.bin"); print("WEIGHTS", flush=True)

# ---- what the rounded model says: the same 16-bit storage, so the last layers' rounding is tiny but not zero
cap = {"eye": {}, "read": {}}; hk = []
for l, b in enumerate(eye.blocks): hk.append(b.mlp.linear_fc2.register_forward_pre_hook(lambda m_, a, l=l: cap["eye"].__setitem__(l, a[0].reshape(-1, 4096))))
for l, b in enumerate(lm.layers): hk.append(b.mlp.down_proj.register_forward_pre_hook(lambda m_, a, l=l: cap["read"].__setitem__(l, a[0][0])))
at = {}; blob = []; n = 0
def keep(k, v): global n; v = v.float().contiguous(); at[k] = [n, list(v.shape)]; d = v.numpy().tobytes(); blob.append(d); n += len(d)
tail = lambda o: unit(o.last_hidden_state[0])
img = photo("moon", GAZE["moon"]); img.save(OUT + "test.png"); eo = eye(patches(img), grid_thw=torch.tensor([[1, D, D]])); keep("see", eo.pooler_output); [keep(f"deep{j}", x) for j, x in enumerate(eo.deepstack_features)]; keep("eyefire", torch.stack([cap["eye"][l][:8] for l in range(24)]))
o = run(img=img, output_hidden_states=True, output_attentions=True); keep("hid", torch.stack([h[0] for h in o.hidden_states])); keep("photo", tail(o)[-1]); keep("look", torch.stack([a[0, :, -1] for a in o.attentions])); keep("fire", torch.stack([cap["read"][l][-1] for l in range(28)]))
T = ["a boot", "the american flag", "brun ost på skiva", "Something to wash clothes with!"]; keep("text", torch.stack([tail(run(t))[-1] for t in T])); o = run(T[0], output_hidden_states=True); keep("thid", torch.stack([h[0] for h in o.hidden_states]))
open(OUT + "test.bin", "wb").write(b"".join(blob)); json.dump({"at": at, "texts": T, "ids": [ids(t) for t in T]}, open(OUT + "test.json", "w")); print("TEST", flush=True)

print("ALL DONE", flush=True)
