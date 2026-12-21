"""Names every script a page needs in the page itself, so they are fetched together and not one after another. Run after changing imports or version numbers."""
import re, os
from pathlib import Path
os.chdir(Path(__file__).parent.parent)
def needs(src, seen):
    for f in re.findall(r"from '\./([\w.]+\?v=\d+)'", Path("js", src.split("?")[0]).read_text()):
        if f not in seen: seen.append(f); needs(f, seen)
    return seen
for page in sorted(Path(".").glob("*.html")):
    t = re.sub(r'<link rel="(?:modulepreload|preconnect)" [^>]*>\n', "", page.read_text()); m = re.search(r'<script type="module" src="js/([\w.]+\?v=\d+)"></script>', t)
    if not m: continue
    tags = '<link rel="preconnect" href="https://inside-models.leon-hesthaug.workers.dev" crossorigin>\n' + "".join(f'<link rel="modulepreload" href="js/{f}">\n' for f in [m[1], *needs(m[1], [])]); page.write_text(t.replace("</head>", tags + "</head>", 1)); print(page, tags.count("modulepreload"))
