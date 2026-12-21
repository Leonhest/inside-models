"""The small pictures the two own networks learn: .local/nca/*.png (80 x 80, see-through) and .local/flow/*.png (640 x 640, see-through). Earth and astronaut for the cells were made once and are kept."""
import json, numpy as np
from PIL import Image, ImageDraw, ImageEnhance
S = 640; tiles = json.load(open(".local/groceries/tiles.json"))["tiles"]; crop = lambda i: Image.open(tiles[i][1]).convert("RGB")
# the cells: one washing powder box, cut out along its edges (points measured on the crop scaled to 490)
q = crop(4); k = 490 / max(q.size); P = [(113, 13), (476, 92), (470, 150), (390, 418), (10, 294), (4, 256)]; m = Image.new("L", (q.width * 4, q.height * 4)); ImageDraw.Draw(m).polygon([(x / k * 4, y / k * 4) for x, y in P], fill=255); m = m.resize(q.size, Image.BOX)
a = np.dstack([np.asarray(ImageEnhance.Color(q).enhance(1.25)), np.asarray(m)]).astype(float); ys, xs = np.where(a[..., 3] > 0); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; a[..., :3] *= a[..., 3:] / 255; h, w = a.shape[:2]; s = 60 / max(h, w); z = np.stack([np.asarray(Image.fromarray(a[..., c].astype(np.float32)).resize((round(w * s), round(h * s)), Image.BOX)) for c in range(4)], 2); z[..., :3] = np.where(z[..., 3:] > 0, z[..., :3] * 255 / np.maximum(z[..., 3:], 1), 0)
o = Image.new("RGBA", (80, 80)); z = Image.fromarray(np.clip(z, 0, 255).astype(np.uint8)); o.paste(z, ((80 - z.width) // 2, (80 - z.height) // 2)); o.save(".local/nca/groceries.png")
# flow matching
def put(name, rgb, alpha): Image.fromarray(np.dstack([np.asarray(rgb), np.asarray(alpha)]).astype(np.uint8)).save(f".local/flow/{name}.png")
yy, xx = np.mgrid[0:S, 0:S]; disc = ((xx - S / 2 + .5) ** 2 + (yy - S / 2 + .5) ** 2 < (S / 2 - 6) ** 2) * 255; full = np.full((S, S), 255)
e = ImageEnhance.Color(Image.open("assets/earth/photo.jpg").convert("RGB").crop((124, 124, 1912, 1912)).resize((S, S), Image.LANCZOS)).enhance(1.7); put("earth", np.clip((np.asarray(e) / 255) ** 1.2 * 1.12, 0, 1) * 255, disc)
a = Image.open(".local/flow/astronaut.png"); k = S / max(a.size); a = a.resize((round(a.width * k), round(a.height * k)), Image.LANCZOS); f = Image.new("RGBA", (S, S)); f.paste(a, ((S - a.width) // 2, (S - a.height) // 2)); f.save(".local/flow/spacewalk.png")
moon = Image.open("assets/moon/photo.jpg").convert("RGB"); u = moon.width / 400; put("moon", ImageEnhance.Contrast(ImageEnhance.Brightness(moon.crop(tuple(round(v * u) for v in (85, 0, 340, 255))).resize((S, S), Image.LANCZOS)).enhance(1.15)).enhance(1.1), full)
g = Image.new("RGB", (S, S)); al = Image.new("L", (S, S)); n = S // 2 - 6
for j, i in enumerate([4, 35, 31, 48]): q = crop(i); c = min(q.size); x, y = (q.width - c) // 2, (q.height - c) // 2; at = (j % 2 * (S - n), j // 2 * (S - n)); g.paste(q.crop((x, y, x + c, y + c)).resize((n, n), Image.LANCZOS), at); al.paste(255, (*at, at[0] + n, at[1] + n))
put("groceries", g, al)
