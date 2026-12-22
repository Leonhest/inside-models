"""The same 64 grocery crops in the same places as assets/groceries/photo.jpg, but 512 px each, for the photo box."""
import json, numpy as np
from PIL import Image
PICK = json.load(open("internal/tools/groceries.json")); cand = json.load(open(".local/candidates.json")); files = [(k, cand[n][i]) for k, n in enumerate(PICK) for i in PICK[n]]
old = Image.open("assets/groceries/photo.jpg").convert("RGB"); lab = json.load(open("assets/sig/shelf.json"))["label"]; small = lambda im: np.asarray(im.resize((32, 32), Image.BOX)).astype(float)
def fit(f, S): q = Image.open(f).convert("RGB"); r = S / max(q.size); q = q.resize((max(1, round(q.width * r)), max(1, round(q.height * r))), Image.LANCZOS); c = Image.new("RGB", (S, S)); c.paste(q, (0, 0)); return c, Image.open(f).size
all_ = [(k, *fit(f, 512)) for k, f in files]; out = Image.new("RGB", (4096, 4096)); worst = 0; used = set()
for t in range(64):
    b = (t % 8 * 256, t // 8 * 256); ref = small(old.crop((*b, b[0] + 256, b[1] + 256))); d = [abs(small(c) - ref).mean() for _, c, _ in all_]; i = int(np.argmin(d)); assert all_[i][0] == lab[t] and i not in used, (t, i); used.add(i); worst = max(worst, d[i]); out.paste(all_[i][1], (b[0] * 2, b[1] * 2))
out.save("assets/groceries/photo4k.jpg", quality=90); print("worst difference", round(worst, 2), "original sizes", sorted(max(s) for _, _, s in all_)[::9])
