"""Reference numbers for the "look inside" part of js/vlm.js, from the original model in PyTorch. Writes assets/vlm/inside.json; sees.html?test compares."""
import json, sys, numpy as np, torch
sys.path.insert(0, "tools"); import vlm_look as L
from PIL import Image
torch.set_grad_enabled(False); m = L.m; P = dict(m.named_parameters()); ids = json.load(open("assets/vlm/meta.json"))["test"]["ids"]; see = ids.index(248056)
T, V = "model.language_model.layers.", "model.visual.blocks."; fire, eye = {}, {}
for l in range(24): P[T + "0.mlp.down_proj.weight"]; m.model.language_model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda mod, i, l=l: fire.__setitem__(l, i[0].detach().reshape(-1, 3584)))
for l in range(12): m.model.visual.blocks[l].mlp.linear_fc2.register_forward_pre_hook(lambda mod, i, l=l: eye.__setitem__(l, i[0].detach().reshape(-1, 3072)))
img = Image.open("assets/vlm/test.png").convert("RGB"); S = m.model.visual(L.patches(img), grid_thw=torch.tensor([[1, 28, 28]]))
x = dict(input_ids=torch.tensor([ids]), pixel_values=L.patches(img), image_grid_thw=torch.tensor([[1, 28, 28]]), mm_token_type_ids=torch.tensor([[int(i == 248056) for i in ids]]))
try: m(**x)
except TypeError: x.pop("mm_token_type_ids"); m(**x)
def lang(a, b, i=None, j=None):  # a writes, b reads
    g = P[f"{T}{b}.mlp.gate_proj.weight"] * (1 + P[f"{T}{b}.post_attention_layernorm.weight"]); d = P[f"{T}{a}.mlp.down_proj.weight"]
    return (d.T @ g[j]) / g[j].norm() if j is not None else (g @ d[:, i]) / g.norm(dim=1)
def eyes(a, b, i=None, j=None):
    g = P[f"{V}{b}.mlp.linear_fc1.weight"] * P[f"{V}{b}.norm2.weight"]; d = P[f"{V}{a}.mlp.linear_fc2.weight"]; d = d - d.mean(0)
    return (d.T @ g[j]) / g[j].norm() if j is not None else (g @ d[:, i]) / g.norm(dim=1)
f = lambda t: [round(float(v), 6) for v in t[:64]]; w = P[T + "14.mlp.down_proj.weight"][:, 618] * (1 + P["model.language_model.norm.weight"]); E = P["model.language_model.embed_tokens.weight"]
out = {"into3": f(lang(3, 14, j=618)), "into12": f(lang(12, 14, j=618)), "out20": f(lang(14, 20, i=618)), "out23": f(lang(14, 23, i=618)), "eyeInto": f(eyes(2, 5, j=100)), "eyeOut": f(eyes(5, 9, i=100)), "says": f(E[:64] @ w), "top": (E[:248070] @ w).topk(12).indices.tolist(),
       "column": [round(float(v), 5) for v in fire[14][see:see + 196, 618]], "piece": f(fire[9][see + 70]), "eyeMap": [round(float(v), 5) for v in eye[5][:, 100]], "eyeFire": f(eye[7][280:284].abs().mean(0)), "eyeAll": f(eye[7].abs().mean(0))}
json.dump(out, open("assets/vlm/inside.json", "w")); print({k: (len(v), v[:3]) for k, v in out.items()})
