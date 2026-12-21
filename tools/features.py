"""Run DINOv3 ViT-B/16 on one photo and keep the patch features after every block.

usage: features.py photo.jpg .local     (photo is centre-cropped to a square, 2048 px = 128 x 128 patches)
"""
import sys, time
import numpy as np, torch
from PIL import Image
from transformers import AutoModel

Image.MAX_IMAGE_PIXELS = None
src, out = sys.argv[1], sys.argv[2]
SIZE, G = 2048, 128
im = Image.open(src).convert("RGB")
s = min(im.size); x0, y0 = (im.width - s) // 2, (im.height - s) // 2
im = im.crop((x0, y0, x0 + s, y0 + s)).resize((SIZE, SIZE), Image.LANCZOS)
im.save(f"{out}/photo.png")

m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True, attn_implementation="sdpa").eval()
print(type(m).__name__, m.config.num_hidden_layers, "blocks,", sum(p.numel() for p in m.parameters()) / 1e6, "M params")
x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255
x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
t = time.time()
with torch.inference_mode():
    r = m(pixel_values=x, output_hidden_states=True)
    skip = 1 + m.config.num_register_tokens          # CLS + registers
    hs = [m.norm(h)[0, skip:] for h in r.hidden_states]
H = torch.stack(hs).numpy().astype(np.float32)
print("hidden", H.shape, f"{time.time() - t:.0f}s")
assert H.shape[1] == G * G and np.isfinite(H).all()
np.save(f"{out}/hidden.npy", H)
