"""Catches what saved_make.html records, on this computer only: PUT http://127.0.0.1:8824/<model>/<name> -> assets/<model>/saved/<name>"""
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
TO = Path(__file__).resolve().parent.parent / "assets"; PAGE = "http://localhost:8823"


class Keep(BaseHTTPRequestHandler):
    def answer(self, code):
        self.send_response(code); self.send_header("Access-Control-Allow-Origin", PAGE); self.send_header("Access-Control-Allow-Methods", "PUT"); self.send_header("Content-Length", "0"); self.end_headers()

    def do_OPTIONS(self): self.answer(204)

    def do_PUT(self):
        name = self.path[1:]
        if self.headers.get("Origin") != PAGE or not (m := re.fullmatch(r"(live|emb|sig|ijepa|vid|vlm)/([a-z0-9_-]+\.(?:bin|json))", name)): return self.answer(403)
        to = TO / m[1] / "saved" / m[2]; to.parent.mkdir(exist_ok=True); to.write_bytes(self.rfile.read(int(self.headers["Content-Length"]))); self.answer(200)

    def log_message(self, *a): pass


ThreadingHTTPServer(("127.0.0.1", 8824), Keep).serve_forever()
