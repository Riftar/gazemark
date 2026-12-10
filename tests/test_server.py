import json
import os
import sys
import threading
import unittest
import urllib.request
import urllib.error

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from gazemark.pngio import read_png          # noqa: E402
from gazemark.server import Handler          # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402
from tests.test_fixtures import _ensure_fixtures  # noqa: E402

PORT = 8477
BASE = "http://127.0.0.1:%d" % PORT
FRAME = os.path.join(ROOT, "fixtures", "frames", "frame_001.png")


def _setUpModule():
    _ensure_fixtures()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


_srv = None


def setUpModule():
    global _srv
    _srv = _setUpModule()


def tearDownModule():
    if _srv:
        _srv.shutdown()


def _get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return r.status, r.read()


def _post_raw(path, body, headers=None):
    req = urllib.request.Request(BASE + path, data=body, method="POST")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class TestServer(unittest.TestCase):
    def test_root_serves_client(self):
        status, body = _get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"GAZEMARK", body)

    def test_non_root_static_file(self):
        """Static branch must serve more than / (regression guard for
        the dropped-static-branch class of bug)."""
        status, body = _get("/app.js")
        self.assertEqual(status, 200)
        self.assertIn(b"api/frame", body)

    def test_traversal_rejected(self):
        status, body = _post_raw("/", b"")  # POST / is 404
        self.assertEqual(status, 404)
        try:
            _get("/../gazemark/server.py")
        except urllib.error.HTTPError as e:
            self.assertIn(e.code, (403, 404))
        else:
            self.fail("traversal not rejected")

    def test_frame_post_happy_path(self):
        with open(FRAME, "rb") as f:
            png = f.read()
        status, body = _post_raw("/api/frame", png)
        self.assertEqual(status, 200)
        res = json.loads(body)
        self.assertIn("faces", res)
        gt = json.load(open(os.path.join(
            ROOT, "fixtures", "frames", "ground_truth.json")))
        fr = next(x for x in gt["frames"] if x["file"] == "frame_001.png")
        self.assertEqual(len(res["faces"]), len(fr["faces"]))

    def test_frame_post_deterministic(self):
        with open(FRAME, "rb") as f:
            png = f.read()
        _, a = _post_raw("/api/frame", png)
        _, b = _post_raw("/api/frame", png)
        self.assertEqual(a, b)

    def test_garbage_is_422(self):
        status, body = _post_raw("/api/frame", b"garbage bytes here")
        self.assertEqual(status, 422)
        self.assertIn(b"error", body)

    def test_empty_body_is_400(self):
        status, _ = _post_raw("/api/frame", b"",
                              {"Content-Length": "0"})
        self.assertEqual(status, 400)

    def test_unknown_param_is_400(self):
        with open(FRAME, "rb") as f:
            png = f.read()
        status, _ = _post_raw("/api/frame?seed=1", png)
        self.assertEqual(status, 400)

    def test_oversize_body_is_413(self):
        from unittest import mock
        import gazemark.server as srv
        with mock.patch.object(srv, "MAX_BODY", 64):
            status, _ = _post_raw("/api/frame", b"x" * 128)
        self.assertEqual(status, 413)

    def test_unknown_path_is_404(self):
        status, _ = _post_raw("/api/nope", b"x")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
