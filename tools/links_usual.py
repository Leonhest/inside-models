"""How strongly each neuron of Qwen3.5-0.8B fires when it fires, for tools/links.py: the other models have this in their range.bin, Qwen has none.
Runs the original model on the page's photos and questions (the pictures tools/vlm_look.py saved) and keeps, per neuron, the 98th percentile of how far it moves off zero.
    .venv/bin/python tools/links_usual.py      -> assets/vlm/eyes_usual.bin (12 x 3072) and text_usual.bin (24 x 3584), float32
"""
import sys, numpy as np, torch
from PIL import Image
sys.path.insert(0, "tools"); import vlm_look as V
seen = {"eyes": [[] for _ in range(12)], "text": [[] for _ in range(24)]}
def keep(side, l): return lambda mod, a: seen[side][l].append(a[0].detach().reshape(-1, a[0].shape[-1]).abs().float().cpu())
inner = V.m.model; [b.mlp.linear_fc2.register_forward_pre_hook(keep("eyes", l)) for l, b in enumerate(inner.visual.blocks)]; [b.mlp.down_proj.register_forward_pre_hook(keep("text", l)) for l, b in enumerate(inner.language_model.layers)]
for name, q in [("moon", "What is this?"), ("spacewalk", "Describe this picture in one sentence."), ("earth", "What is this?"), ("g0", "What product is this?"), ("g3", "What product is this?"), ("g6", "What product is this?")]:
    V.answer(Image.open(f".local/qwen35/{name}.png").convert("RGB"), q, 40); print(name, flush=True)
for side, n in (("eyes", 3072), ("text", 3584)):
    u = torch.stack([torch.cat(x).quantile(.98, 0) if len(torch.cat(x)) < 1 << 24 else torch.cat(x)[::2].quantile(.98, 0) for x in seen[side]]).numpy().astype("<f4"); assert u.shape[1] == n
    u.tofile(f"assets/vlm/{side}_usual.bin"); print(side, u.shape, u.mean(1).round(3))
