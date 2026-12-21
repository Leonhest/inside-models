"""V-JEPA 2 (ViT-L, 16 frames) -> assets/vid/ for js/video.js: 8 bits a number with a scale per 32 numbers, as in emb_export.py. Then the original code runs with the very same rounded weights: test.* to check the browser against."""
import sys; sys.path.insert(0, "tools"); from vid_look import *
OUT = "assets/vid/"; os.makedirs(OUT, exist_ok=True); sd = dict(m.named_parameters()); get = lambda n: sd[n].data.float()
CL = ("ball", "bear", "ski"); V = {c: video(strip(f".local/vid/{c}.png")) for c in CL}; before = {c: encode(V[c])[0] for c in CL}
class File:
    def __init__(s): s.b, s.at, s.n = [], {}, 0
    def add(s, name, d): s.at[name] = s.n // 16; s.b.append(d); s.n += len(d); p = -s.n % 16; s.b.append(b"\0" * p); s.n += p
    def vec(s, name, v): s.add(name, v.contiguous().float().numpy().tobytes())
    def m8(s, name, w):
        o, i = w.shape; g = w.reshape(o, i // 32, 32); c = g.abs().amax(-1, keepdim=True).clamp_min(1e-7).half().float().clamp_min(1e-7); q = (g / c * 127).round().clamp(-127, 127); s.add(name, q.to(torch.int8).numpy().tobytes()); s.add(name + "_s", c[..., 0].half().numpy().tobytes()); return (q / 127 * c).reshape(o, i)
    def lin(s, name, keys):      # one or more layers on top of each other
        r = s.m8(name, torch.cat([get(k + ".weight") for k in keys])); s.vec(name + "_b", torch.cat([get(k + ".bias") for k in keys])); n = 0
        for k in keys: w = sd[k + ".weight"]; w.copy_(r[n:n + len(w)]); n += len(w)
    def norm(s, name, key): s.vec(name, get(key + ".weight")); s.vec(name + "_b", get(key + ".bias"))
    def save(s, p): open(OUT + p, "wb").write(b"".join(s.b)); return s.at
meta = {}; C = "pooler.cross_attention_layer."; P = "vjepa2.predictor."; F = File()
k = "vjepa2.encoder.embeddings.patch_embeddings.proj"; r = F.m8("pe", get(k + ".weight").reshape(1024, -1)); F.vec("pe_b", get(k + ".bias")); sd[k + ".weight"].copy_(r.reshape(1024, 3, 2, 16, 16))
F.norm("fin", "vjepa2.encoder.layernorm"); F.lin("ge", [P + "embeddings.predictor_embeddings"]); F.vec("mask", get(P + "embeddings.mask_tokens")[0]); F.norm("gfin", P + "layernorm"); F.lin("gout", [P + "proj"])
F.norm("c1", C + "layer_norm1"); F.lin("ckv", [C + "cross_attn.k_proj", C + "cross_attn.v_proj"]); q = get("pooler.query_tokens")[0]; F.vec("cq", q @ get(C + "cross_attn.q_proj.weight").T + get(C + "cross_attn.q_proj.bias")); F.vec("query", q); F.norm("c2", C + "layer_norm2"); F.lin("cup", [C + "mlp.fc1"]); F.lin("cdown", [C + "mlp.fc2"])
w = torch.zeros(192, 1024); w[:174] = get("classifier.weight"); b = torch.zeros(192); b[:174] = get("classifier.bias"); r = F.m8("cls", w); F.vec("cls_b", b); sd["classifier.weight"].copy_(r[:174]); meta["all"] = F.save("all.bin")
def blocks(name, n, pre, a, n1, n2, o):
    for l in range(n):
        F = File(); p = f"{pre}{l}."; F.lin("qkv", [p + a + x for x in (("query", "key", "value") if o == "proj" else ("q_proj", "k_proj", "v_proj"))]); F.lin("o", [p + a + o]); F.lin("up", [p + "mlp.fc1"]); F.lin("down", [p + "mlp.fc2"]); F.norm("n1", p + n1); F.norm("n2", p + n2); meta[name] = F.save(f"{name[0]}{l:02}.bin")
blocks("watch", 24, "vjepa2.encoder.layer.", "attention.", "norm1", "norm2", "proj"); blocks("guess", 12, P + "layer.", "attention.", "norm1", "norm2", "proj"); blocks("decide", 3, "pooler.self_attention_layers.", "self_attn.", "layer_norm1", "layer_norm2", "out_proj")
T = {c: encode(V[c])[0] for c in CL}; [print(c, "rounded against original", torch.cosine_similarity(T[c], before[c]).mean().item(), NAMES[decide(T[c][None]).argmax()], flush=True) for c in CL]
ln_ = torch.cat([ln(x) for x in before.values()]); ln_.mean(0).numpy().astype("<f4").tofile(OUT + "mean.bin")
short = lambda s: s.replace("[", "").replace("]", ""); json.dump({"at": meta, "names": [short(n) for n in NAMES]}, open(OUT + "meta.json", "w"))

at = {}; blob = []; n = 0
def keep(k, v): global n; v = v.float().contiguous(); at[k] = [n, list(v.shape)]; d = v.numpy().tobytes(); blob.append(d); n += len(d)
Image.open(".local/vid/ball.png").save(OUT + "test.png"); v = V["ball"]; hid = {}; cap = {}
def spy(mods, name):
    for l, b in enumerate(mods): b.mlp.fc2.register_forward_pre_hook(lambda m_, a, l=l: cap.__setitem__((name, l), a[0][0])); b.register_forward_hook(lambda m_, a, o, l=l: hid.__setitem__((name, l), (o[0] if isinstance(o, tuple) else o)[0]))
spy(enc.layer, "w"); spy(pred.layer, "g"); spy(m.pooler.self_attention_layers, "d")
h = encode(v); keep("whid", torch.stack([hid["w", l][::64] for l in range(24)])); keep("wfire", cap["w", 12][::64]); keep("fin", h[0]); keep("dec", m.classifier(m.pooler(h))[0]); keep("dhid", torch.stack([hid["d", l][::64] for l in range(3)]))
a = enc.layer[12]; x = a.norm1(hid["w", 11][None]); at_ = a.attention; sh = (1, 2048, 16, 64); ids_ = at_.get_position_ids(x); Q = at_.apply_rotary_embeddings(at_.query(x).view(sh).transpose(1, 2), ids_); K = at_.apply_rotary_embeddings(at_.key(x).view(sh).transpose(1, 2), ids_); keep("look", (Q[0, :, [700]] @ K[0].transpose(-1, -2) / 8).softmax(-1)[:, 0])
al = torch.arange(2048); t = al // 256; vis, hide = al[t < 5], al[t >= 5]; h = encode(v, vis); keep("seen", h[0]); keep("guess", guess(h, vis, hide, 0)[0]); keep("ghid", torch.stack([hid["g", l][::64] for l in range(12)])); keep("decseen", m.classifier(m.pooler(h))[0])
open(OUT + "test.bin", "wb").write(b"".join(blob)); json.dump(at, open(OUT + "test.json", "w")); print("ALL DONE")
