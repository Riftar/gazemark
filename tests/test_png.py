import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gazemark.pngio import encode_png, decode_png   # noqa: E402


class TestPngRoundTrip(unittest.TestCase):
    def test_round_trip_exact(self):
        rows = [[(x % 256, (x + y) % 256, (x * 2) % 256) for x in range(40)]
                for y in range(30)]
        data = encode_png(40, 30, rows)
        w, h, out = decode_png(data)
        self.assertEqual((w, h), (40, 30))
        self.assertEqual(out, rows)

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            decode_png(b"not a png at all")
        with self.assertRaises(ValueError):
            decode_png(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    def test_decode_rgba_drops_alpha(self):
        # canvas-exported PNGs are RGBA; a 1x1 RGBA image must decode to RGB
        import struct, zlib
        raw = b"\x00\xff\x00\x00\x80"
        def chunk(tag, payload):
            crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + tag + payload + \
                struct.pack(">I", crc)
        ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
               + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
        w, h, rows = decode_png(png)
        self.assertEqual((w, h), (1, 1))
        self.assertEqual(rows, [[(255, 0, 0)]])


if __name__ == "__main__":
    unittest.main()
