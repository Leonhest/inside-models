"""V-JEPA 2 in the original code: the encoder on a clip (or only part of it), the predictor, the decision."""
import os, json, numpy as np, torch
from PIL import Image
from transformers import VJEPA2ForVideoClassification
torch.set_grad_enabled(False); DEV = "cuda" if os.environ.get("GPU") else "cpu"; torch.set_num_threads(int(os.environ.get("THREADS", 6)))
m = VJEPA2ForVideoClassification.from_pretrained(".local/vjepa2", attn_implementation="sdpa", dtype=torch.float32).eval().to(DEV); enc, pred = m.vjepa2.encoder, m.vjepa2.predictor; NAMES = list(json.load(open(".local/vjepa2/config.json"))["id2label"].values())
MEAN, STD = np.array([.485, .456, .406]), np.array([.229, .224, .225])
strip = lambda f: np.stack([np.asarray(Image.open(f).convert("RGB"))[:, i * 256:(i + 1) * 256] for i in range(16)])
video = lambda a: torch.tensor((a / 255. - MEAN) / STD, dtype=torch.float32).permute(0, 3, 1, 2)[None].to(DEV)       # 1 x 16 x 3 x 256 x 256
def encode(v, keep=None):
    x = enc.embeddings(v); pos = None
    if keep is not None: x = x[:, keep]; pos = keep[None]
    for b in enc.layer: x = b(x, pos)[0]
    return enc.layernorm(x)
ln = lambda h: torch.nn.functional.layer_norm(h, h.shape[-1:])
def guess(h, keep, hide, token=1):          # h: what the encoder said about the parts it saw
    e = pred.embeddings; x = torch.cat([e.predictor_embeddings(h), e.mask_tokens[token].expand(1, len(hide), -1)], 1); pos = torch.cat([keep, hide]); o = pos.argsort(); x, pos = x[:, o], pos[o][None]
    for b in pred.layer: x = b(x, pos)[0]
    x = pred.proj(pred.layernorm(x)); return x[:, torch.isin(pos[0], hide)]
decide = lambda h: m.classifier(m.pooler(h)).softmax(-1)[0]
