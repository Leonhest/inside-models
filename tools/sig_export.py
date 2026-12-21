"""SigLIP 2 base (patch 16, 224) -> assets/sig/ for js/engine.js: the eyes, the words, and reference numbers.

Both towers are 12 blocks like DINOv3's, so the block files keep the same layout; the bias of k comes last."""
import json, os, numpy as np, torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
torch.set_grad_enabled(False); A = "assets/sig/"; os.makedirs(A + "words/tok", exist_ok=True); P = ".local/siglip2"
m = AutoModel.from_pretrained(P).eval(); tk = AutoTokenizer.from_pretrained(P); sd = {k: v.numpy() for k, v in m.state_dict().items()}
def half(*a): x = np.concatenate([np.asarray(v).ravel() for v in a]).astype("<f2"); assert np.isfinite(x).all(); return x
ONE = np.ones(768)
for tower, out in [("vision_model", A), ("text_model", A + "words/")]:
    for l in range(12):
        p = f"{tower}.encoder.layers.{l}."; g = lambda n: sd[p + n]
        half(g("layer_norm1.weight"), g("layer_norm1.bias"), g("self_attn.q_proj.weight"), g("self_attn.q_proj.bias"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight"), g("self_attn.v_proj.bias"), g("self_attn.out_proj.weight"), g("self_attn.out_proj.bias"), ONE,
             g("layer_norm2.weight"), g("layer_norm2.bias"), g("mlp.fc1.weight"), g("mlp.fc1.bias"), g("mlp.fc2.weight"), g("mlp.fc2.bias"), ONE, g("self_attn.k_proj.bias")).tofile(f"{out}b{l:02d}.bin")
v, t, h = "vision_model.", "text_model.", "vision_model.head."; iw, ib = sd[h + "attention.in_proj_weight"], sd[h + "attention.in_proj_bias"]
half(sd[v + "embeddings.patch_embedding.weight"], sd[v + "embeddings.patch_embedding.bias"], sd[v + "embeddings.position_embedding.weight"], sd[v + "post_layernorm.weight"], sd[v + "post_layernorm.bias"],
     iw[768:1536], ib[768:1536], iw[1536:], ib[1536:], sd[h + "attention.out_proj.weight"], sd[h + "attention.out_proj.bias"], sd[h + "layernorm.weight"], sd[h + "layernorm.bias"], sd[h + "mlp.fc1.weight"], sd[h + "mlp.fc1.bias"], sd[h + "mlp.fc2.weight"], sd[h + "mlp.fc2.bias"],
     iw[:768] @ sd[h + "probe"].ravel() + ib[:768]).tofile(A + "embed.bin")          # the last row is the question the pooling head asks
half(sd[t + "embeddings.position_embedding.weight"], sd[t + "final_layer_norm.weight"], sd[t + "final_layer_norm.bias"], sd[t + "head.weight"], sd[t + "head.bias"]).tofile(A + "words/embed.bin")
E = sd[t + "embeddings.token_embedding.weight"]
for i in range(250): half(E[i * 1024:(i + 1) * 1024]).tofile(f"{A}words/tok/{i:03d}.bin")
voc = tk.get_vocab(); inv = [""] * 256000
for w, i in voc.items():
    if i < 256000: inv[i] = w
json.dump(inv, open(A + "words/vocab.json", "w"), ensure_ascii=False, separators=(",", ":"))
# ---- reference numbers
norm = lambda x: x / x.norm(dim=-1, keepdim=True)
im = Image.open("assets/live/test.png").convert("RGB"); x = torch.tensor(np.asarray(im).transpose(2, 0, 1)[None] / 127.5 - 1, dtype=torch.float32)
o = m.vision_model(x, output_hidden_states=True); torch.stack([s[0] for s in o.hidden_states]).numpy().astype("<f4").tofile(A + "test_hidden.bin")
T = ["this is a photo of a visor.", "this is a photo of sjokolade.", "this is a photo of milk carton, 1 liter!", "this is a photo of an astronaut's boot.", "this is a photo of brunost på brød.", "this is a photo of 牛乳 🚀."]
ids = [tk(s, padding="max_length", max_length=64, truncation=True).input_ids for s in T]; r = m.get_text_features(input_ids=torch.tensor(ids)); r = norm(r if torch.is_tensor(r) else r.pooler_output)
hd, H = m.vision_model.head, o.last_hidden_state[0]; a = hd.attention.out_proj(H @ hd.attention.in_proj_weight[1536:].T + hd.attention.in_proj_bias[1536:]); q = norm(a + hd.mlp(hd.layernorm(a)))
json.dump({"texts": T, "ids": ids, "scale": float(m.logit_scale.exp()), "bias": float(m.logit_bias), "text": r[:, :64].tolist(), "pool": norm(o.pooler_output)[0].tolist(), "where": (q @ r.T).T.tolist(), "match": (norm(o.pooler_output) @ r.T)[0].tolist()}, open(A + "test.json", "w"))
print("pad", ids[0][-3:], ids[0][:12], "hidden max", [round(float(s.abs().max()), 1) for s in o.hidden_states])
