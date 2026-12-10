#!/usr/bin/env python3
"""Loopback server. http.server, stdlib only.

GET  /            -> www/index.html (and other static files from www/)
POST /api/frame   -> body: raw PNG bytes (frame sliced by the client)
                    -> JSON analysis: faces, bboxes, eyes, gaze vectors

Bound to 127.0.0.1. No network exposure, no state, no persistence:
frames are analyzed in memory and dropped.
"""
import json
import os
import posixpath
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gazemark.pngio import decode_png       # noqa: E402
from gazemark.detect import analyze         # noqa: E402

WWW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "www")
MAX_BODY = 8 * 1024 * 1024   # 8 MB frame cap
_ALLOWED_PARAMS = set()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            path = "/index.html"
        rel = posixpath.normpath(path).lstrip("/")
        if rel.startswith(".."):
            return self._send(404, '{"error":"not found"}')
        full = os.path.realpath(os.path.join(WWW, rel))
        if not full.startswith(os.path.realpath(WWW) + os.sep):
            return self._send(404, '{"error":"not found"}')
        if not os.path.isfile(full):
            return self._send(404, '{"error":"not found"}')
        ctype = ("text/html" if full.endswith(".html")
                 else "application/javascript" if full.endswith(".js")
                 else "text/plain")
        try:
            with open(full, "rb") as f:
                return self._send(200, f.read(), ctype)
        except OSError:
            return self._send(404, '{"error":"not found"}')

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/frame":
            return self._send(404, '{"error":"not found"}')
        query = self.path.split("?", 1)[1] if "?" in self.path else ""
        unknown = [k for k, _ in
                   (kv.split("=", 1) for kv in query.split("&") if kv)
                   if k not in _ALLOWED_PARAMS]
        if unknown:
            return self._send(400, '{"error":"unknown parameter"}')

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._send(400, '{"error":"bad content-length"}')
        if length <= 0:
            return self._send(400, '{"error":"empty body"}')
        if length > MAX_BODY:
            return self._send(413, '{"error":"frame too large"}')
        body = self.rfile.read(length)
        try:
            w, h, rows = decode_png(body)
        except ValueError as e:
            return self._send(422, json.dumps({"error": str(e)}))
        result = analyze(w, h, rows)
        return self._send(200, json.dumps(result, sort_keys=True))


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("gazemark on http://127.0.0.1:%d" % port)
    srv.serve_forever()


if __name__ == "__main__":
    main()
