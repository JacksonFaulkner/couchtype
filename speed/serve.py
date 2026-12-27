"""Serves speed/www, and nothing else, for the tracker speed test. Phones reach it through ngrok, so anybody with the link can too:
no clips, no app, no camera pictures here. A page sends back only its timings, kept in speed/results.jsonl.
"""
import gzip
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {"/" + str(f.relative_to(HERE / "www")): f for f in (HERE / "www").rglob("*") if f.is_file()}  # fixed list: no path is ever built from a request
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}
SMALL = {f: gzip.compress(f.read_bytes(), 6) for f in FILES.values() if f.suffix in (".wasm", ".mjs", ".js")}  # the runtimes are 40 MB, a third of that packed
RESULTS, MOST = HERE / "results.jsonl", 2_000_000


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def reply(self, code, body=b"", kind="text/plain", keep="no-store", packed=False):
        self.send_response(code)
        if packed:
            self.send_header("Content-Encoding", "gzip")
        for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": keep, "Cross-Origin-Opener-Policy": "same-origin",
                     "Cross-Origin-Embedder-Policy": "require-corp", "X-Content-Type-Options": "nosniff"}.items():  # the first two allow CPU threads
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        f = FILES.get("/index.html" if path == "/" else path)
        if not f:
            return self.reply(404)
        big = f.suffix in (".onnx", ".wasm", ".task")
        packed = f in SMALL and "gzip" in self.headers.get("Accept-Encoding", "")
        self.reply(200, SMALL[f] if packed else f.read_bytes(), KINDS.get(f.suffix, "application/octet-stream"), "public, max-age=86400" if big else "no-store", packed)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if self.path != "/result" or not 0 < n < 5000 or (RESULTS.exists() and RESULTS.stat().st_size > MOST):
            self.close_connection = True
            return self.reply(400)
        try:
            got = json.loads(self.rfile.read(n))
        except ValueError:
            return self.reply(400)
        with open(RESULTS, "a") as f:
            f.write(json.dumps(dict(at=time.strftime("%F %T"), got=got)) + "\n")
        self.reply(200)

    def log_message(self, *a):
        pass


print("http://localhost:8770", flush=True)
ThreadingHTTPServer(("127.0.0.1", 8770), Handler).serve_forever()
