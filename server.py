"""Local recorder for couch typing clips. Run: python3 server.py"""
import json
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PORT = 8765
SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
PAGES = {"/": ("index.html", "text/html; charset=utf-8")}
for name in ("english", "english_1k", "english_5k", "sentences"):
    PAGES[f"/words/{name}.json"] = (f"words/{name}.json", "application/json")


class Handler(SimpleHTTPRequestHandler):
    def reply(self, code, body=b"", ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/stats":
            metas = [json.loads(p.read_text()) for p in DATA.glob("*/*.json")]
            kept = [m for m in metas if not m.get("discarded")]
            body = {"clips": len(kept), "chars": sum(len(m["text"]) for m in kept)}
            return self.reply(200, json.dumps(body).encode())
        if path == "/texts":  # what has been recorded, so the page can choose useful prompts
            metas = [json.loads(p.read_text()) for p in sorted(DATA.glob("*/*.json"))]
            body = [{"text": m["text"], "mode": m.get("mode", "couch")} for m in metas if not m.get("discarded")]
            return self.reply(200, json.dumps(body).encode())
        if path not in PAGES:
            return self.reply(404)
        file, ctype = PAGES[path]
        self.reply(200, (ROOT / file).read_bytes(), ctype)

    def do_POST(self):
        # The custom header blocks other websites from posting here.
        if self.headers.get("X-Couch") != "1":
            return self.reply(403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        session, clip, ext = q.get("session", ""), q.get("clip", ""), q.get("ext", "")
        if not SAFE_ID.fullmatch(session) or not SAFE_ID.fullmatch(clip):
            return self.reply(400)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        folder = DATA / session
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / f"{clip}.json"
        if url.path == "/video" and ext in ("mp4", "webm"):
            (folder / f"{clip}.{ext}").write_bytes(body)
        elif url.path == "/meta":  # written last: a .json means the clip is complete
            meta.write_text(json.dumps(json.loads(body)))
        elif url.path == "/discard" and meta.exists():
            meta.write_text(json.dumps({**json.loads(meta.read_text()), "discarded": True}))
        else:
            return self.reply(404)
        self.reply(200, b"{}")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Open http://localhost:{PORT}  (Ctrl+C to quit)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
