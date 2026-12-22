"""Serve a private, one-run browser smoke test outside the deployable folder."""
import argparse
import secrets
from threading import Event
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from build_pages import OUTPUT

parser = argparse.ArgumentParser()
parser.add_argument("screenshot", type=Path, help="Full-map PNG with two visible rings")
parser.add_argument("--port", type=int, default=5053)
args = parser.parse_args()
fixture = args.screenshot.read_bytes()
token = secrets.token_urlsafe(20)
finished = Event()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(OUTPUT.parent), **kw)

    def do_GET(self):
        if self.path in (f"/{token}/waiting", f"/{token}/done"):
            if self.path.endswith("/waiting"):
                finished.wait(timeout=140)
                finished.clear()
            else:
                finished.set()
            self.send_response(204)
            self.end_headers()
        elif self.path in (f"/{token}", f"/{token}/image"):
            is_image = self.path.endswith("/image")
            body = fixture if is_image else Path(__file__).with_name("verify_pages.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png" if is_image else "text/html;charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/Ring-Console/"):
            super().do_GET()
        else:
            self.send_error(404)


server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
print(f"http://127.0.0.1:{args.port}/{token}", flush=True)
server.serve_forever()
