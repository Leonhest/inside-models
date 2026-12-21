"""Run the original Qwen3.5-0.8B on our pictures: what it answers, and whether its attention points at what it names."""
import sys, torch, numpy as np
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoModelForImageTextToText, AutoTokenizer
torch.set_num_threads(4); P = ".local/qwen35"; N = 448; G = N // 32
tk = AutoTokenizer.from_pretrained(P); m = AutoModelForImageTextToText.from_pretrained(P, dtype=torch.float32, attn_implementation="eager").eval()
CROP = {"moon": (.2, 0, .66)}
def picture(name):
    if name.startswith("g"): return Image.open("assets/resnet/groceries.jpg").convert("RGB").crop((int(name[1:]) * 384, 0, int(name[1:]) * 384 + 384, 384)).resize((N, N), Image.BICUBIC)
    i = Image.open(f"assets/{name}/photo.jpg").convert("RGB"); w, h = i.size; c = min(w, h)
    if name in CROP: x, y, s = CROP[name]; q = (x * w, y * h, x * w + s * c, y * h + s * c)
    else: q = ((w - c) / 2, (h - c) / 2, (w + c) / 2, (h + c) / 2)
    return i.resize((N, N), Image.BICUBIC, box=q)
def patches(img):      # (G*2)^2 rows of 3 x 2 x 16 x 16, in blocks of 2 x 2
    a = torch.tensor(np.asarray(img)).float().permute(2, 0, 1) / 127.5 - 1; a = a.reshape(3, G, 2, 16, G, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
    return a.reshape(-1, 3, 1, 16, 16).expand(-1, 3, 2, 16, 16).reshape(G * G * 4, -1)
def prompt(q): return tk.encode("<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * (G * G) + "<|vision_end|>" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
def answer(img, q, n=60):
    ids = prompt(q); x = torch.tensor([ids]); grid = torch.tensor([[1, G * 2, G * 2]])
    with torch.inference_mode(): o = m.generate(input_ids=x, attention_mask=torch.ones_like(x), mm_token_type_ids=(x == 248056).int(), pixel_values=patches(img), image_grid_thw=grid, max_new_tokens=n, do_sample=False, return_dict_in_generate=True, output_attentions=True)
    return ids, o.sequences[0, len(ids):].tolist(), o.attentions
if __name__ == "__main__":
    for name, q in [("moon", "What is this?"), ("spacewalk", "Describe this picture in one sentence."), ("earth", "Hva er dette?"), ("g0", "What product is this?"), ("g3", "What product is this?"), ("g6", "Hvilket produkt er dette?")]:
        img = picture(name); ids, out, att = answer(img, q); s = ids.index(248056); print(f"\n{name} | {q}\n ", tk.decode(out))
        A = torch.stack([torch.stack([l[0, :, -1, s:s + G * G] for l in step if l is not None]) for step in att]); print("  to the picture, per layer", A.sum(-1).mean((0, 2)).numpy().round(2))      # word, layer, head, patch
        np.savez(f".local/qwen35/look_{name}.npz", att=A.numpy(), out=out); img.save(f".local/qwen35/{name}.png")
