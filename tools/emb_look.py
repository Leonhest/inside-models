"""Qwen3-VL-Embedding 2B, the original: a photo or a sentence in, one vector of 2048 numbers out. Kept at 16 bits; each layer is widened to 32 bits only while it runs, so it fits next to everything else."""
import json, os, numpy as np, torch
from PIL import Image
from transformers import Qwen3VLModel, AutoTokenizer
torch.set_grad_enabled(False); torch.set_num_threads(6); GPU = os.environ.get('GPU'); P = ".local/qwen3vl-embed"; G = 14; N = G * 32; PAD = 151655
tk = AutoTokenizer.from_pretrained(P); m = Qwen3VLModel.from_pretrained(P, dtype=torch.float32 if GPU else torch.bfloat16, attn_implementation="eager").eval(); m.to("cuda" if GPU else "cpu"); torch.set_default_device("cuda" if GPU else "cpu"); lm, eye = m.language_model, m.visual
def wide(mod): mod.register_forward_pre_hook(lambda m_, a: (m_.float(), None)[1]); mod.register_forward_hook(lambda m_, a, o: (m_.bfloat16(), None)[1])
if not GPU:
    for b in [*eye.blocks, *lm.layers]: wide(b)
for b in [eye.patch_embed, eye.pos_embed, eye.merger, *eye.deepstack_merger_list, lm.norm]: b.float()
lm.embed_tokens.register_forward_hook(lambda m_, a, o: o.float())
unit = lambda x: x / x.norm(dim=-1, keepdim=True)
def patches(img): a = torch.tensor(np.asarray(img)).float().permute(2, 0, 1) / 127.5 - 1; a = a.reshape(3, G, 2, 16, G, 2, 16).permute(1, 4, 2, 5, 0, 3, 6); return a.reshape(-1, 3, 1, 16, 16).expand(-1, 3, 2, 16, 16).reshape(G * G * 4, -1)
def ids(text=None): return tk.encode("<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n" + (text if text is not None else "<|vision_start|>" + "<|image_pad|>" * (G * G) + "<|vision_end|>") + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=True)
def run(text=None, img=None, **k):      # -> everything the model gives; .last_hidden_state[0, -1] is the answer before it is made one long
    x = torch.tensor([ids(text)]); e = torch.nn.functional.embedding(x, lm.embed_tokens.weight).float()
    if img is None: return m(inputs_embeds=e, attention_mask=torch.ones_like(x), position_ids=torch.arange(x.shape[1])[None, None].expand(3, 1, -1), **k)
    return m(input_ids=x, attention_mask=torch.ones_like(x), mm_token_type_ids=(x == PAD).int(), pixel_values=patches(img), image_grid_thw=torch.tensor([[1, G * 2, G * 2]]), **k)
sheet = Image.open("assets/groceries/photo.jpg").convert("RGB"); S = sheet.width // 8
def crop(i): return sheet.crop((i % 8 * S, i // 8 * S, i % 8 * S + S, i // 8 * S + S)).resize((N, N), Image.BICUBIC)
def photo(n, g): i = Image.open(f"assets/{n}/photo.jpg").convert("RGB"); w = i.width; return i.resize((N, N), Image.BICUBIC, box=[v * w for v in (g[0] - g[2] / 2, g[1] - g[2] / 2, g[0] + g[2] / 2, g[1] + g[2] / 2)])
GAZE = {"moon": (.52, .31, .6), "spacewalk": (.5, .5, 1), "earth": (.5, .5, 1)}
