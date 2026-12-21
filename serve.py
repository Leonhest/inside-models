"""The local server: http://localhost:8823. Pages are always checked for a newer version, so Chrome never shows an old one.

git does not hold the model files (assets/**/*.bin). A missing one is fetched from where the public site keeps them.
"""
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

FILES = 'https://inside-models.leon-hesthaug.workers.dev/'


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?')[0]
        if path.startswith('/assets/') and path.endswith('.bin') and not os.path.exists('.' + path):
            self.send_response(307)
            self.send_header('Location', FILES + path[1:])
            self.send_header('Content-Length', '0')
            return self.end_headers()
        if path == '/internal/model.js' and not os.path.exists('.' + path):  # see js/own.js
            body = b'export default null;\n'
            self.send_response(200)
            self.send_header('Content-Type', 'text/javascript')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        span = self.headers.get('Range', '')
        if span.startswith('bytes=') and path.endswith('.bin') and os.path.exists('.' + path):  # a piece of a file, as js/files.js piece() asks for
            a, b = (int(x) for x in span[6:].split('-')); size = os.path.getsize('.' + path); b = min(b, size - 1)
            with open('.' + path, 'rb') as f: f.seek(a); body = f.read(b - a + 1)
            self.send_response(206)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Range', f'bytes {a}-{b}/{size}')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        super().do_GET()

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')  # ask first; unchanged files are not sent again
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    ThreadingHTTPServer(('127.0.0.1', int(os.environ.get('PORT', 8823))), Handler).serve_forever()
