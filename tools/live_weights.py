"""Weights of DINOv3 ViT-B/16 as plain half-precision files for js/engine.js, and a reference answer to test it."""
import glob, os, numpy as np, torch
from PIL import Image
from transformers import AutoModel
A = "assets/live/"; m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True).eval()
sd = {k: v.numpy() for k, v in m.state_dict().items()}; pre = next(k for k in sd if k.endswith("layer.0.norm1.weight"))[:-len("layer.0.norm1.weight")]
half = lambda *a: np.concatenate([x.ravel() for x in a]).astype("<f2")
e = "embeddings."
half(sd[e + "patch_embeddings.weight"], sd[e + "patch_embeddings.bias"], sd[e + "cls_token"], sd[e + "register_tokens"], sd["norm.weight"], sd["norm.bias"]).tofile(A + "embed.bin")
ORDER = ["norm1.weight", "norm1.bias", "attention.q_proj.weight", "attention.q_proj.bias", "attention.k_proj.weight", "attention.v_proj.weight", "attention.v_proj.bias",
         "attention.o_proj.weight", "attention.o_proj.bias", "layer_scale1.lambda1", "norm2.weight", "norm2.bias", "mlp.up_proj.weight", "mlp.up_proj.bias",
         "mlp.down_proj.weight", "mlp.down_proj.bias", "layer_scale2.lambda1"]
for l in range(12):
    w = half(*[sd[f"{pre}layer.{l}.{n}"] for n in ORDER]); assert np.isfinite(w).all(); w.tofile(A + f"b{l:02d}.bin")
print("block values", w.size)
im = Image.open(".local/photo.png").convert("RGB").crop((700, 0, 1400, 700)).resize((224, 224), Image.BICUBIC); im.save(A + "test.png")
x = (np.asarray(im) / 255 - [.485, .456, .406]) / [.229, .224, .225]
acts = []
hs = [mod.mlp.act_fn for n, mod in m.named_modules() if n.endswith(tuple(f"layer.{i}" for i in range(12)))]
for n, mod in m.named_modules():
    if n.endswith("mlp.up_proj"): mod.register_forward_hook(lambda a, b, o: acts.append(torch.nn.functional.gelu(o)[0].numpy()))
with torch.inference_mode(): o = m(torch.tensor(x.transpose(2, 0, 1)[None], dtype=torch.float32), output_hidden_states=True)
np.stack([h[0].numpy() for h in o.hidden_states]).astype("<f4").tofile(A + "test_hidden.bin"); np.stack(acts).astype("<f4").tofile(A + "test_acts.bin")
print([round(float(h.abs().max()), 1) for h in o.hidden_states], len(acts), float(np.stack(acts).max()))
