"""Minimal 8-bit PNG reader/writer. Stdlib only (zlib, struct).

Supports the subset this repo needs: 8-bit depth, non-interlaced, color
types 0 (grayscale), 2 (RGB), 6 (RGBA). Canvas-exported PNGs from the
browser client are RGBA, so type 6 support is required, alpha dropped.
Anything else raises ValueError with a clear message - an honest
boundary, not a silent wrong answer.
"""
import struct
import zlib

_SIG = b"\x89PNG\r\n\x1a\n"


def encode_png(width, height, rows):
    """Encode 8-bit RGB rows [(r,g,b), ...] -> PNG bytes."""
    if len(rows) != height:
        raise ValueError("row count mismatch")
    raw = bytearray()
    for row in rows:
        if len(row) != width:
            raise ValueError("row width mismatch")
        raw.append(0)  # filter: none
        for px in row:
            raw.extend(px)

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (_SIG + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))


def write_png(path, width, height, rows):
    with open(path, "wb") as f:
        f.write(encode_png(width, height, rows))


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png(data):
    """PNG bytes -> (width, height, rows of (r, g, b) tuples)."""
    if not data.startswith(_SIG):
        raise ValueError("not a PNG")
    pos, idat, meta = 8, bytearray(), None
    while pos + 8 <= len(data):
        (ln,) = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            meta = struct.unpack(">IIBBBBB", payload)
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    if meta is None:
        raise ValueError("missing IHDR")

    w, h, depth, ctype, _comp, _filt, inter = meta
    if depth != 8 or inter != 0:
        raise ValueError("need 8-bit non-interlaced PNG")
    if ctype not in (0, 2, 6):
        raise ValueError("unsupported color type %d" % ctype)
    nch = {0: 1, 2: 3, 6: 4}[ctype]

    stride = w * nch
    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error as e:
        raise ValueError("corrupt IDAT (%s)" % e)

    rows, prev, p = [], bytearray(stride), 0
    for _y in range(h):
        ftype = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        if len(line) != stride:
            raise ValueError("truncated image data")
        p += stride
        for x in range(stride):
            if ftype == 0:
                continue
            a = line[x - nch] if x >= nch else 0
            b = prev[x]
            c = prev[x - nch] if x >= nch else 0
            if ftype == 1:
                line[x] = (line[x] + a) & 255
            elif ftype == 2:
                line[x] = (line[x] + b) & 255
            elif ftype == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif ftype == 4:
                line[x] = (line[x] + _paeth(a, b, c)) & 255
            else:
                raise ValueError("bad filter type %d" % ftype)
        prev = line
        row = []
        for x in range(w):
            i = x * nch
            if ctype == 0:
                row.append((line[i], line[i], line[i]))
            else:  # RGB or RGBA (alpha dropped)
                row.append((line[i], line[i + 1], line[i + 2]))
        rows.append(row)
    return w, h, rows


def read_png(path):
    with open(path, "rb") as f:
        data = f.read()
    return decode_png(data)
