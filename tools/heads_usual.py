"""How much each attention head usually says: the size (root mean square) of its output, before the layer that mixes the heads back together, over a few photos, captions or clips.
tools/links.py multiplies what a head writes by this, as it multiplies what a neuron writes by how strongly it usually fires. Checked on DINOv3 by switching off one head at a time:
the order of the heads that matter for a neuron then agrees with the real change about twice as well (0.50 against 0.25) as from the weights alone.

    GPU=1 python tools/heads_usual.py dino sig_eyes sig_words emb_eyes emb_photo emb_words vid_watch vid_guess vid_decide ijepa_eyes ijepa_guess vlm_eyes vlm_text
writes .local/heads/<name>.bin: float32, blocks x heads (zeros for a block without heads)."""
import glob, os, sys; sys.path.insert(0, "tools")
import numpy as np, torch
from PIL import Image
torch.set_grad_enabled(False); OUT = ".local/heads/"; os.makedirs(OUT, exist_ok=True)
GPU = bool(os.environ.get("GPU")); DEV = "cuda" if GPU and torch.cuda.is_available() else "cpu"
PHOTOS = ["moon", "spacewalk", "earth"]; rs = np.random.default_rng(0)
CAPTIONS = ["a photo of a dog", "a red apple on a table", "two people walking in the rain", "a drawing of a house", "where can I buy milk?", "an astronaut on the moon", "a carton of orange juice", "a blurry street at night"]

def square(name, n, box=None):
    i = Image.open(f"assets/{name}/photo.jpg").convert("RGB"); w, h = i.size; c = min(w, h); box = box or ((w - c) / 2, (h - c) / 2, (w + c) / 2, (h + c) / 2)
    return i.resize((n, n), Image.BICUBIC, box=box)
def views(n):        # each photo whole, and two random squares of it
    o = []
    for p in PHOTOS:
        o.append(square(p, n)); w, h = Image.open(f"assets/{p}/photo.jpg").size
        for _ in range(2): s = rs.uniform(.35, .8) * min(w, h); x, y = rs.uniform(0, w - s), rs.uniform(0, h - s); o.append(square(p, n, (x, y, x + s, y + s)))
    return o

def outproj(layer):      # the layer that mixes the heads back together: the last plain linear layer inside the block's attention
    for n, c in (layer.named_children() if layer is not None else []):
        lin = [m for m in c.modules() if isinstance(m, torch.nn.Linear)]
        if ("attn" in n or "attention" in n) and not n.startswith("linear") and lin: return lin[-1]
    return None

class Sizes:             # sums the squares of every head's output, block by block
    def __init__(s, layers, heads):
        s.n = len(layers); s.H = heads; s.sum = np.zeros((s.n, heads)); s.count = np.zeros(s.n); s.hooks = []
        for l, layer in enumerate(layers):
            p = outproj(layer)
            if p is not None: s.hooks.append(p.register_forward_pre_hook(lambda m_, a, l=l: s.add(l, a[0])))
    def add(s, l, x): x = x.detach().float().reshape(-1, s.H, x.shape[-1] // s.H); s.sum[l] += (x ** 2).mean(-1).sum(0).cpu().numpy(); s.count[l] += x.shape[0]
    def save(s, name, out=None):
        for h in s.hooks: h.remove()
        a = np.sqrt(s.sum / np.maximum(s.count, 1)[:, None]).astype("<f4"); assert np.isfinite(a).all() and (a[s.count > 0] > 0).all(), name
        a.tofile(out or OUT + name + ".bin"); print(name, a.shape, "blocks with heads", int((s.count > 0).sum()), "typical", float(np.median(a[s.count > 0])), flush=True)

def dino(change=None, name="dino", out=None):      # change(model) may swap in other weights first
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", local_files_only=True).eval(); change and change(m); m.to(DEV)
    M, S = np.array([.485, .456, .406]), np.array([.229, .224, .225]); X = torch.tensor(np.stack([(np.asarray(v, np.float32) / 255 - M) / S for v in views(224)]), dtype=torch.float32).permute(0, 3, 1, 2).to(DEV)
    z = Sizes(m.model.layer, 12); m(pixel_values=X); z.save(name, out)

def siglip(which):
    from transformers import AutoModel, AutoTokenizer
    m = AutoModel.from_pretrained(".local/siglip2").eval().to(DEV)
    if which == "eyes":
        X = torch.tensor(np.stack([np.asarray(v, np.float32) / 127.5 - 1 for v in views(224)])).permute(0, 3, 1, 2).to(DEV); z = Sizes(m.vision_model.encoder.layers, 12); m.vision_model(pixel_values=X); z.save("sig_eyes")
    else:
        tk = AutoTokenizer.from_pretrained(".local/siglip2"); z = Sizes(m.text_model.encoder.layers, 12)
        ids = torch.tensor(tk([f"this is {c}." for c in CAPTIONS], padding="max_length", max_length=64, truncation=True).input_ids).to(DEV); m.text_model(input_ids=ids); z.save("sig_words")

def emb(which):
    import emb_look as E
    if which == "eyes": z = Sizes(E.eye.blocks, 16); [E.run(img=v) for v in views(E.N)[:6]]; z.save("emb_eyes")
    elif which == "photo": z = Sizes(E.lm.layers, 16); [E.run(img=v) for v in views(E.N)[:6]]; z.save("emb_photo")
    else: z = Sizes(E.lm.layers, 16); [E.run(text=c) for c in CAPTIONS]; z.save("emb_words")

def vjepa(which):
    import vid_look as V
    al = torch.arange(2048, device=V.DEV); clips = []
    for p in PHOTOS:      # a slow move over each photo
        i = Image.open(f"assets/{p}/photo.jpg").convert("RGB"); w, h = i.size; s = min(w, h); o = []
        for k in range(16): t = k / 15; z_ = s * (.9 - .3 * t); x, y = (w - z_) * (.2 + .6 * t), (h - z_) * .5; o.append(np.asarray(i.resize((256, 256), Image.BICUBIC, box=(x, y, x + z_, y + z_))))
        clips.append(V.video(np.stack(o)))
    if which == "watch": z = Sizes(V.enc.layer, 16); [V.encode(v) for v in clips]; z.save("vid_watch")
    elif which == "decide": z = Sizes(V.m.pooler.self_attention_layers, 16); [V.decide(V.encode(v)) for v in clips]; z.save("vid_decide")
    else:
        z = Sizes(V.pred.layer, 12)
        for v in clips:
            r, q = al % 256 // 16, al % 16; hide = (r >= 4) & (r < 12) & (q >= 4) & (q < 12); vis, hi = al[~hide], al[hide]; V.guess(V.encode(v, vis), vis, hi, 0)
        z.save("vid_guess")

def ijepa(which):
    import ijepa as I
    net = I.IJepa(); z = Sizes([None] * (32 if which == "eyes" else 12), 16); pre = "target_encoder.blocks." if which == "eyes" else "predictor.predictor_blocks."; lin = net.lin
    def spy(k, x):
        if k.startswith(pre) and k.endswith("attn.proj"): z.add(int(k[len(pre):].split(".")[0]), x)
        return lin(k, x)
    net.lin = spy; im = I.pre(np.stack([np.asarray(v) for v in views(224)]))
    if which == "eyes": net.eyes(im)
    else: net.guess(net.eyes(im, I.VIS.to(I.DEV)), I.VIS.to(I.DEV), I.HID.to(I.DEV))
    z.save("ijepa_" + which)

def vlm(which):
    import vlm_look as Q
    if GPU: Q.m.to(DEV)
    if which == "eyes": z = Sizes(Q.m.model.visual.blocks, 12)
    else: z = Sizes(Q.m.model.language_model.layers, 8)
    for name, q in [("moon", "What is this?"), ("spacewalk", "Describe this picture in one sentence."), ("g0", "What product is this?")]:
        img = Q.picture(name); ids = Q.prompt(q); x = torch.tensor([ids]).to(Q.m.device); grid = torch.tensor([[1, Q.G * 2, Q.G * 2]]).to(Q.m.device)
        Q.m.generate(input_ids=x, attention_mask=torch.ones_like(x), mm_token_type_ids=(x == 248056).int(), pixel_values=Q.patches(img).to(Q.m.device), image_grid_thw=grid, max_new_tokens=12, do_sample=False)
    z.save("vlm_" + which)

JOBS = {"dino": dino, "sig_eyes": lambda: siglip("eyes"), "sig_words": lambda: siglip("words"), "emb_eyes": lambda: emb("eyes"), "emb_photo": lambda: emb("photo"), "emb_words": lambda: emb("words"),
        "vid_watch": lambda: vjepa("watch"), "vid_guess": lambda: vjepa("guess"), "vid_decide": lambda: vjepa("decide"), "ijepa_eyes": lambda: ijepa("eyes"), "ijepa_guess": lambda: ijepa("guess"),
        "vlm_eyes": lambda: vlm("eyes"), "vlm_text": lambda: vlm("text")}
if __name__ == "__main__":
    for n in sys.argv[1:]: JOBS[n]()
