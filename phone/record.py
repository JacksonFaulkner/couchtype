"""Records typing clips from a phone that stands low in front of the hands. Same clip format as server.py, kept in data_phone/.

  make phone     prints the link to open on the phone

The link goes through ngrok, so the page itself is public. Everything else needs the key after the # in the link.
"""
import hmac
import json
import os
import re
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "words").is_dir())  # works from phone/ and from the work folder
DATA = Path(os.environ.get("COUCH_PHONE", ROOT / "data_phone"))
PORT = int(os.environ.get("COUCH_PHONE_PORT", 8771))
CLIP_MB, ALL_GB = 60, 10


def key():
    f = DATA / "key.txt"
    if not f.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        f.touch(0o600)
        f.write_text(secrets.token_urlsafe(18))
    return f.read_text().strip()


KEY = key()


def metas():
    return [m for m in (json.loads(p.read_text()) for p in DATA.glob("*/*.json")) if not m.get("discarded")]


def put(path, data):  # a broken connection or a stop never leaves half a file under the real name
    part = path.with_name(f"{path.name}.{secrets.token_hex(4)}.part")
    part.write_bytes(data)
    os.replace(part, path)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120

    def reply(self, code, body=b"{}", kind="application/json"):
        if code >= 400:
            self.close_connection = True  # an unread body must not pass for the next request
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}.items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def known(self):
        return hmac.compare_digest(self.headers.get("X-Key", "").encode(), KEY.encode())

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path != "/texts":
            return self.reply(404)
        if not self.known():
            return self.reply(403)
        read = lambda name: json.loads((ROOT / "words" / name).read_text())["sentences"]
        test = read("sentences_test.json")
        got = metas()
        self.reply(200, json.dumps(dict(train=[s for s in read("sentences.json") if s not in test], test=test, done=[m["text"] for m in got],
                                        spots=max([int(m.get("spot", 0)) for m in got], default=0), spotted=sum("spot" in m for m in got))).encode())

    def do_POST(self):
        if not self.known():
            return self.reply(403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        size = int(self.headers.get("Content-Length") or 0)
        if not re.fullmatch(r"\d{14}", q.get("session", "")) or not re.fullmatch(r"\d{4}", q.get("clip", "")) or not 0 <= size < CLIP_MB * 2 ** 20:
            return self.reply(400)
        body = self.rfile.read(size)
        if len(body) != size:  # the connection broke half way
            return self.reply(408)
        folder = DATA / q["session"]
        meta = folder / f"{q['clip']}.json"
        if url.path == "/video" and q.get("ext") in ("mp4", "webm"):
            if sum(f.stat().st_size for f in DATA.rglob("*") if f.is_file()) > ALL_GB * 2 ** 30:
                return self.reply(507)
            folder.mkdir(exist_ok=True)
            put(folder / f"{q['clip']}.{q['ext']}", body)
        elif url.path == "/meta" and folder.is_dir():  # written last: a .json means the clip is complete
            new = json.loads(body)
            if meta.exists() and json.loads(meta.read_text()).get("discarded"):  # sent twice: a deleted clip stays deleted
                new["discarded"] = True
            put(meta, json.dumps(new).encode())
        elif url.path == "/discard":  # nothing there yet: nothing to do
            if meta.exists():
                put(meta, json.dumps({**json.loads(meta.read_text()), "discarded": True}).encode())
        else:
            return self.reply(404)
        self.reply(200)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"http://localhost:{PORT}/#{KEY}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
