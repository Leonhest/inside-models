"""Downloads models from Hugging Face into .local/ (resumes, then checks sha256 of the large files)."""
import hashlib, json, os, subprocess, sys, urllib.request
WANT = {"siglip2": "google/siglip2-base-patch16-224", "vjepa2": "facebook/vjepa2-vitl-fpc16-256-ssv2", "qwen3vl-embed": "Qwen/Qwen3-VL-Embedding-2B"}
for d, m in WANT.items():
    info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{m}?blobs=true")); rev = info["sha"]
    for s in info["siblings"]:
        n = s["rfilename"]
        if not (n.endswith((".json", ".safetensors", ".txt", ".jinja", ".py")) or n == "README.md") or "/" in n: continue
        p = f".local/{d}/{n}"
        if not (os.path.exists(p) and os.path.getsize(p) == s["size"]): subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "8", "-o", p, f"https://huggingface.co/{m}/resolve/{rev}/{n}"], check=True)
        want = (s.get("lfs") or {}).get("sha256")
        if want:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while b := f.read(1 << 24): h.update(b)
            assert h.hexdigest() == want, p
        print(d, n, s["size"], "ok" if want else "", flush=True)
print("ALL DONE", flush=True)
