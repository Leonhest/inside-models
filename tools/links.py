"""Connections, worked out once from the weights, for every neuron and every head of the transformer pages: links.bin next to each network's range.bin.

Every part of a block reads from the list of numbers each patch carries and adds to it. So one part feeds a later one by as much as the later one reads of what the earlier one writes:
  writes: a neuron writes its column of the down weights, times how far it moves off zero when it fires (from its range.bin, measured on our photos).
          a head writes through its output weights, times how much it usually says (.local/heads/<name>.bin from tools/heads_usual.py).
  reads:  a neuron reads through its up (and gate) rows, a head through its query, key, value (and gate) rows, each group scaled to length 1.
  strength = how much of what A writes B reads, root mean square over B's groups. In a block the heads come before the neurons.
For each part the file keeps the 24 neurons and 8 heads it gets most from (earlier) and the 24 neurons and 8 heads that get most from it (later).
Layout: per part, in block order and in each block its neurons then its heads, 64 entries of 3 bytes: into neurons, into heads, out neurons, out heads.
An entry is id | level << 18; id = block * (neurons + heads) + neuron, or + neurons + head; level 1 to 63 is its strength against the strongest of its list; 0 is empty.

    .venv/bin/python tools/links.py [names...]       # all: dino sig_eyes sig_words emb_eyes emb_photo emb_words vid_watch vid_guess vid_decide ijepa_eyes ijepa_guess vlm_eyes vlm_text
Runs on a machine with a graphics card (the big ones take minutes); DINOv3 also on the Mac with DEV=cpu. The Smart-Checkout model: internal/tools (same rules, its own q, k and v).
"""
import json, sys, time, numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, "tools"); from gentle import breathe
import os; DEV = os.environ.get("DEV") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"); torch.set_grad_enabled(False)      # DEV=cpu: a small model on the Mac without its GPU
TOP, TOPH = 24, 8

class Src:
    def __init__(s, path): s.f = safe_open(path, "pt")
    def __call__(s, n): return s.f.get_tensor(n).float()

def ones(n): return torch.ones(n)

# a block, as the rules above need it: reads and writes, all as float32 on the CPU; the GPU copies are made as they are needed
def block(ln1, ln2, q, k, v, o, up, down, gate=None, qgate=None, heads=12, kv=None, ls1=None, ls2=None):
    W = ln1.numel(); kv = kv or heads; D = o.shape[1] // heads; ls1 = ls1 if ls1 is not None else ones(W); ls2 = ls2 if ls2 is not None else ones(W)
    b = {"W": W, "H": heads, "D": D, "M": down.shape[1]}
    if q is not None:
        g = heads // kv; Q = q.reshape(heads, D, W) * ln1; K = k.reshape(kv, D, W)[torch.arange(heads) // g] * ln1; V = v.reshape(kv, D, W)[torch.arange(heads) // g] * ln1
        groups = [Q, K, V] + ([qgate.reshape(heads, D, W) * ln1] if qgate is not None else [])
        b["hread"] = torch.stack([x / x.flatten(1).norm(dim=1)[:, None, None] for x in groups], 1)        # heads, groups, D, W
        Oh = (o * ls1[:, None]).reshape(W, heads, D).permute(1, 0, 2)                                         # heads, W, D
        b["hwrite"] = Oh                                                                                      # heads, W, D: what it writes per unit it says; times how much it usually says (tools/heads_usual.py)
    else: b["H"] = 0
    rows = [up * ln2] + ([gate * ln2] if gate is not None else [])
    b["nread"] = torch.stack([r / r.norm(dim=1, keepdim=True) for r in rows])                                # groups, M, W
    b["nwrite"] = down * ls2[:, None]                                                                         # W, M
    return b

def qkv(t, W): return t[:W], t[W:2 * W], t[2 * W:]

# ---------------------------------------------------------------- the networks
def dino(qkv_from=None):
    from transformers import AutoModel
    sd = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True).state_dict(); pre = next(k for k in sd if k.endswith("layer.0.norm1.weight"))[:-len("layer.0.norm1.weight")]; g = lambda n: sd[pre + n].float()
    for l in range(12):
        p = f"layer.{l}."; q, k, v = g(p + "attention.q_proj.weight"), g(p + "attention.k_proj.weight"), g(p + "attention.v_proj.weight")
        if qkv_from: a = torch.from_numpy(np.fromfile(f"{qkv_from}a{l:02d}.bin", "<f2").astype(np.float32)); q, k, v = a[:768 * 768].reshape(768, 768), a[768 * 769:768 * 1537].reshape(768, 768), a[768 * 1537:768 * 2305].reshape(768, 768)
        yield block(g(p + "norm1.weight"), g(p + "norm2.weight"), q, k, v, g(p + "attention.o_proj.weight"), g(p + "mlp.up_proj.weight"), g(p + "mlp.down_proj.weight"), ls1=g(p + "layer_scale1.lambda1"), ls2=g(p + "layer_scale2.lambda1"))

def siglip(side):
    f = Src(".local/siglip2/model.safetensors")
    for l in range(12):
        p = f"{side}_model.encoder.layers.{l}."; a = p + "self_attn."
        yield block(f(p + "layer_norm1.weight"), f(p + "layer_norm2.weight"), f(a + "q_proj.weight"), f(a + "k_proj.weight"), f(a + "v_proj.weight"), f(a + "out_proj.weight"), f(p + "mlp.fc1.weight"), f(p + "mlp.fc2.weight"))

def vit_fused(path, pre, n, heads, fc=("mlp.fc1", "mlp.fc2"), attn="attn"):
    f = Src(path)
    for l in range(n):
        p = f"{pre}{l}."; W = f(p + "norm1.weight").numel(); q, k, v = qkv(f(p + f"{attn}.qkv.weight"), W)
        yield block(f(p + "norm1.weight"), f(p + "norm2.weight"), q, k, v, f(p + f"{attn}.proj.weight"), f(p + fc[0] + ".weight"), f(p + fc[1] + ".weight"), heads=heads)

def vjepa(part):
    f = Src(".local/vjepa2/model.safetensors")
    if part == "decide":
        for l in range(3):
            p = f"pooler.self_attention_layers.{l}."; a = p + "self_attn."
            yield block(f(p + "layer_norm1.weight"), f(p + "layer_norm2.weight"), f(a + "q_proj.weight"), f(a + "k_proj.weight"), f(a + "v_proj.weight"), f(a + "out_proj.weight"), f(p + "mlp.fc1.weight"), f(p + "mlp.fc2.weight"), heads=16)
        return
    pre, n, heads = ("vjepa2.encoder.layer.", 24, 16) if part == "watch" else ("vjepa2.predictor.layer.", 12, 12)
    for l in range(n):
        p = pre + f"{l}."; a = p + "attention."
        yield block(f(p + "norm1.weight"), f(p + "norm2.weight"), f(a + "query.weight"), f(a + "key.weight"), f(a + "value.weight"), f(a + "proj.weight"), f(p + "mlp.fc1.weight"), f(p + "mlp.fc2.weight"), heads=heads)

def ijepa(part):
    names = json.load(open(".local/ijepa/names.json")); mm = np.memmap(".local/ijepa/weights.bin", np.uint8, "r")
    g = lambda k: torch.from_numpy(np.frombuffer(mm[names[k]["at"]:names[k]["at"] + names[k]["bytes"]].tobytes(), np.float32).copy()).reshape(names[k]["shape"])
    pre, n = ("target_encoder.blocks.", 32) if part == "eyes" else ("predictor.predictor_blocks.", 12)
    for l in range(n):
        p = pre + f"{l}."; W = g(p + "norm1.weight").numel(); q, k, v = qkv(g(p + "attn.qkv.weight"), W)
        yield block(g(p + "norm1.weight"), g(p + "norm2.weight"), q, k, v, g(p + "attn.proj.weight"), g(p + "mlp.fc1.weight"), g(p + "mlp.fc2.weight"), heads=16)

def qwen_text(path, n, heads, kv, plus, look=lambda l: True):
    f = Src(path)
    for l in range(n):
        p = f"model.language_model.layers.{l}."; a = p + "self_attn."; nm = lambda x: f(x) + plus
        if look(l):
            q = f(a + "q_proj.weight"); D = f(a + "o_proj.weight").shape[1] // heads; qg = None
            if q.shape[0] == 2 * heads * D: q = q.reshape(heads, 2, D, -1); q, qg = q[:, 0].reshape(heads * D, -1), q[:, 1].reshape(heads * D, -1)       # Qwen3.5: each head's query, then its gate
            yield block(nm(p + "input_layernorm.weight"), nm(p + "post_attention_layernorm.weight"), q, f(a + "k_proj.weight"), f(a + "v_proj.weight"), f(a + "o_proj.weight"), f(p + "mlp.up_proj.weight"), f(p + "mlp.down_proj.weight"), gate=f(p + "mlp.gate_proj.weight"), qgate=qg, heads=heads, kv=kv)
        else:      # a block of memory: its neurons are parts, its memory is not
            yield block(nm(p + "input_layernorm.weight"), nm(p + "post_attention_layernorm.weight"), None, None, None, torch.zeros(1024, heads * 256), f(p + "mlp.up_proj.weight"), f(p + "mlp.down_proj.weight"), gate=f(p + "mlp.gate_proj.weight"), heads=heads)

E = ".local/qwen3vl-embed/model.safetensors"; Q = ".local/qwen35/model.safetensors"
NETS = {  # name: (blocks, file with how strongly each neuron fires, output)
    "dino": (lambda: dino(), "assets/live/range.bin", "assets/live/links.bin"),
    "sig_eyes": (lambda: siglip("vision"), "assets/sig/range.bin", "assets/sig/links.bin"),
    "sig_words": (lambda: siglip("text"), "assets/sig/words/range.bin", "assets/sig/words/links.bin"),
    "emb_eyes": (lambda: vit_fused(E, "model.visual.blocks.", 24, 16, ("mlp.linear_fc1", "mlp.linear_fc2")), "assets/emb/eyes_range.bin", "assets/emb/eyes_links.bin"),
    "emb_photo": (lambda: qwen_text(E, 28, 16, 8, 0.), "assets/emb/photo_range.bin", "assets/emb/photo_links.bin"),
    "emb_words": (lambda: qwen_text(E, 28, 16, 8, 0.), "assets/emb/words_range.bin", "assets/emb/words_links.bin"),
    "vid_watch": (lambda: vjepa("watch"), "assets/vid/watch_range.bin", "assets/vid/watch_links.bin"),
    "vid_guess": (lambda: vjepa("guess"), "assets/vid/guess_range.bin", "assets/vid/guess_links.bin"),
    "vid_decide": (lambda: vjepa("decide"), "assets/vid/decide_range.bin", "assets/vid/decide_links.bin"),
    "ijepa_eyes": (lambda: ijepa("eyes"), "assets/ijepa/eyes_range.bin", "assets/ijepa/eyes_links.bin"),
    "ijepa_guess": (lambda: ijepa("guess"), "assets/ijepa/guess_range.bin", "assets/ijepa/guess_links.bin"),
    "vlm_eyes": (lambda: vit_fused(Q, "model.visual.blocks.", 12, 12, ("mlp.linear_fc1", "mlp.linear_fc2")), "assets/vlm/eyes_usual.bin", "assets/vlm/eyes_links.bin"),
    "vlm_text": (lambda: qwen_text(Q, 24, 8, 2, 1., lambda l: l % 4 == 3), "assets/vlm/text_usual.bin", "assets/vlm/text_links.bin"),
}

def fires(path, n, M):      # how far each neuron moves off zero when it fires, either way: a range.bin holds 4 numbers per neuron, its usual level and how far above it it goes; a *_usual.bin one
    a = np.fromfile(path, "<f4")
    if a.size == n * M * 4: r = a.reshape(n, M, 4); a = np.maximum(np.abs(r[..., 0]), np.abs(r[..., 0] + r[..., 1]))
    return torch.from_numpy(np.abs(a.reshape(n, M)).astype(np.float32))

def heads(p, n, H):      # how much each head usually says, measured by tools/heads_usual.py
    assert os.path.exists(p), f"{p} is missing: run tools/heads_usual.py first"; return torch.from_numpy(np.fromfile(p, "<f4").reshape(n, H))

def merge(vals, ids, v, i, k):      # keep the k strongest of what was kept and what is new, row by row
    if v.shape[1] == 0: return vals, ids
    V = torch.cat([vals, v], 1); I = torch.cat([ids, i], 1); t = V.topk(min(k, V.shape[1]), 1); return t.values, I.gather(1, t.indices)

def run(name, blocks=None, out=None, fire=None, says=None):
    make, fpath, opath = NETS.get(name, (None, fire, out)); blocks = list(blocks or make()); n = len(blocks); M = blocks[0]["M"]; H = max(b["H"] for b in blocks); S = M + H
    typ = fires(fpath, n, M); t0 = time.time()
    g = lambda x: x.to(DEV, torch.float32 if DEV == "cpu" else torch.float16)
    # what every block writes, on the GPU: neurons (W, M) times how strongly they fire, heads (heads, W, D)
    says = heads(says or f".local/heads/{name}.bin", n, H)
    NW = [g(b["nwrite"] * typ[l][None]) for l, b in enumerate(blocks)]; HW = [g(b["hwrite"] * says[l, :b["H"], None, None]) if b["H"] else None for l, b in enumerate(blocks)]
    keep = lambda rows, k: [torch.zeros(rows, k, device=DEV), torch.zeros(rows, k, dtype=torch.long, device=DEV)]
    # for each block, two lists per part, each [strengths, ids]: what it gets most from (neurons, heads) and what gets most from it (neurons, heads)
    into = [[keep(b["M"] + b["H"], TOP), keep(b["M"] + b["H"], TOPH)] for b in blocks]; outof = [[keep(b["M"] + b["H"], TOP), keep(b["M"] + b["H"], TOPH)] for b in blocks]
    def add(lst, rows, v, ids, k): lst[0][rows], lst[1][rows] = merge(lst[0][rows], lst[1][rows], v, ids[None].expand(v.shape[0], -1), k)
    ar = lambda n: torch.arange(n, device=DEV)
    for bi, b in enumerate(blocks):
        NR = g(b["nread"]); HR = g(b["hread"]) if b["H"] else None      # groups, M, W   /   heads, groups, D, W
        for a in range(bi + 1):
            A = blocks[a]
            for k in (0, 1):      # what a writes: its neurons, then its heads
                if (k == 0 and a == bi) or (k == 1 and HW[a] is None): continue      # a block's neurons come after its heads and feed only later blocks
                # the strength of every pair: b's readers (rows: neurons, then heads) by a's writers (columns)
                rows = [(torch.einsum("gmw,wj->gmj", NR, NW[a]).float() ** 2).mean(0).sqrt() if k == 0 else (torch.einsum("gmw,hwd->gmhd", NR, HW[a]).float() ** 2).sum(3).mean(0).sqrt()]
                if HR is not None:      # heads read only from earlier blocks
                    rows.append(torch.zeros(b["H"], rows[0].shape[1], device=DEV) if a == bi else (torch.einsum("hgdw,wj->hgdj", HR, NW[a]).float() ** 2).sum(2).mean(1).sqrt() if k == 0 else (torch.einsum("hgdw,kwe->hgdke", HR, HW[a]).float() ** 2).sum((2, 4)).mean(1).sqrt())
                P = torch.cat(rows); wid = a * S + (0 if k == 0 else M) + ar(P.shape[1])
                add(into[bi][k], slice(None), P, wid, TOP if k == 0 else TOPH)
                wrows = slice(0, A["M"]) if k == 0 else slice(A["M"], A["M"] + A["H"]); Pt = P.t()
                add(outof[a][0], wrows, Pt[:, :b["M"]], bi * S + ar(b["M"]), TOP)
                if b["H"]: add(outof[a][1], wrows, Pt[:, b["M"]:], bi * S + M + ar(b["H"]), TOPH)
            if DEV != "cpu": breathe()
        print(f"{name}: block {bi + 1} of {n}, {time.time() - t0:.0f} s", flush=True)
    # one row of 64 entries per part
    rows = []
    for l, b in enumerate(blocks):
        cols = []
        for lst in (into[l], outof[l]):
            for (v, i), k in zip(lst, (TOP, TOPH)):
                v = v.cpu(); i = i.cpu(); top = v[:, :1].clamp(min=1e-12); lev = torch.where(v > 0, (v / top * 63).round().clamp(1, 63), torch.zeros_like(v)).long()
                cols.append((i | (lev << 18)) * (lev > 0))
        rows.append(torch.cat(cols, 1)); rows.append(torch.zeros(H - b["H"], 64, dtype=torch.long))      # every block takes neurons + heads rows, also one without heads, so a part sits at block * (neurons + heads) + its place
    e = torch.cat(rows).numpy().astype("<u4"); assert e.shape[1] == 64 and int((e & 0x3ffff).max()) < 1 << 18
    b3 = np.stack([e & 255, e >> 8 & 255, e >> 16 & 255], -1).astype(np.uint8); b3.tofile(opath)
    print(f"{name}: {e.shape[0]} parts, {b3.nbytes / 1e6:.1f} MB in {time.time() - t0:.0f} s -> {opath}", flush=True)

if __name__ == "__main__":
    for n in sys.argv[1:] or NETS: run(n)
