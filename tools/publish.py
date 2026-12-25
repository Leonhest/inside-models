"""Send the model files (assets/**/*.bin) to the bucket: packed into a few big files, since storage charges per upload.

usage: publish.py [--dry] [--gone PATH ...]   -> new packs in the bucket and worker/index.json; then: cd worker && npx wrangler deploy
Only files that are new or changed since the last time are sent. Files that are not on this computer stay on the site;
--gone takes the named ones (or everything in a folder) off it. git holds everything else.
"""
import hashlib, json, os, subprocess, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
TO, SIZE, BUCKET = Path("worker/index.json"), 240e6, "inside-models"; os.chdir(Path(__file__).parent.parent); old = json.load(open(TO)) if TO.exists() else {}
def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()[:20]
files = sorted(Path("assets").rglob("*.bin")); assert files and not any(p.is_symlink() for p in files); now = {str(p): (p.stat().st_size, digest(p)) for p in files}
gone = tuple(sys.argv[sys.argv.index("--gone") + 1:]) if "--gone" in sys.argv else ()
away = {k: v for k, v in old.items() if k not in now and not any(k == g or k.startswith(g.rstrip("/") + "/") for g in gone)}
index = away | {k: old[k] for k, (n, h) in now.items() if k in old and old[k][2:] == [n, h]}; packs, room = [], 0
for k, (n, h) in now.items():
    if k in index: continue
    if not packs or room + n > SIZE: packs.append([]); room = 0
    packs[-1].append(k); room += n
print(len(now), "files here,", len(away), "only online,", len(index) - len(away), "already there,", len(packs), "packs to send,", round(sum(now[k][0] for p in packs for k in p) / 1e9, 2), "GB", flush=True)
if "--dry" in sys.argv: sys.exit()
lock = threading.Lock()
def send(keys):
    name = "packs/" + hashlib.sha256("".join(now[k][1] for k in keys).encode()).hexdigest()[:16] + ".bin"; at, part = 0, {}
    with tempfile.NamedTemporaryFile(suffix=".bin") as t:
        for k in keys: d = Path(k).read_bytes(); assert len(d) == now[k][0]; t.write(d); part[k] = [name, at, len(d), now[k][1]]; at += len(d)
        t.flush()
        for go in range(3):
            r = subprocess.run(["npx", "-y", "wrangler@latest", "r2", "object", "put", f"{BUCKET}/{name}", "--file", t.name, "--remote"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode == 0: break
        else: raise SystemExit(name + ": " + (r.stderr or r.stdout)[-600:])
    with lock: index.update(part); json.dump(dict(sorted(index.items())), open(TO, "w"), separators=(",", ":")); print("sent", name, round(at / 1e6), "MB,", len(index), "of", len(now) + len(away), flush=True)
with ThreadPoolExecutor(3) as pool: list(pool.map(send, packs))
assert set(index) == set(now) | set(away)
if not packs: json.dump(dict(sorted(index.items())), open(TO, "w"), separators=(",", ":"))
print("ALL SENT")
