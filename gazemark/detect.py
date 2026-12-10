"""Classical gaze estimation from a single frame. Stdlib only.

Pipeline: downsample -> skin-tone mask -> connected components (face
candidates) -> per-face eye band -> darkest-cluster pupils vs
brightest-cluster sclera -> normalized gaze vector per face.

Every step is a pure function of the pixel data with fixed thresholds.
No randomness anywhere: same frame bytes in, same result out.

Honest boundary: this estimates COARSE directional attention (which
side / whether up or down), suitable for "which shelf pulls eyes".
It is not laboratory point-of-regard. Robustness to real-world noise
(low light, motion blur, glasses) is deliberately the expanding work,
not the foundation.
"""

# --- fixed parameters (deterministic tuning, no learning) ---
_DOWNSAMPLE_TARGET = 640   # max dimension of the working grid
_MIN_BLOB = 40             # small-grid pixels; below = not a face
_MAX_BLOB = 40000
_FILL_MIN = 0.40           # blob pixels / bbox area (ellipse ~0.78)
_ASPECT_MIN, _ASPECT_MAX = 0.45, 2.2
_EYE_BAND = (0.30, 0.58)   # fraction of face height
_LUM_DELTA = 25            # pupil/sclera threshold offset from band median
_PAIR_XMIN, _PAIR_XMAX = 0.18, 0.68   # eye separation / face width
_PAIR_DYMAX = 0.10                     # vertical misalign / face height
_CLASS_T = 0.33            # |norm| beyond this = left/right, up/down
_MIN_EYE_CLUSTER = 1       # smallest dark cluster considered
_MAX_EYE_CLUSTER = 400


def _lum(px):
    return (px[0] * 3 + px[1] * 6 + px[2]) // 10


def _is_skin(px):
    r, g, b = px
    mx, mn = max(px), min(px)
    return (r > 95 and g > 40 and b > 20
            and mx - mn > 15 and abs(r - g) > 15
            and r > g and r > b)


def analyze(w, h, rows):
    """Full analysis: (w, h, rows of (r,g,b)) -> result dict."""
    factor = max(1, -(-max(w, h) // _DOWNSAMPLE_TARGET))
    sw = w // factor
    sh = h // factor
    grid = _downsample(w, h, rows, factor, sw, sh)

    skin = [[1 if _is_skin(grid[y][x]) else 0 for x in range(sw)]
            for y in range(sh)]
    blobs = _components(skin, sw, sh)
    faces = []
    for b in blobs:
        face = _face_from_blob(b, grid, sw, sh, factor)
        if face is not None:
            faces.append(face)
    faces.sort(key=lambda f: (f["bbox"][0], f["bbox"][1]))
    return {"width": w, "height": h, "faces": faces}


def _downsample(w, h, rows, factor, sw, sh):
    """Block-average to a sw x sh grid. Integer math, deterministic."""
    grid = []
    for gy in range(sh):
        y0, y1 = gy * factor, min(h, (gy + 1) * factor)
        row = []
        for gx in range(sw):
            x0, x1 = gx * factor, min(w, (gx + 1) * factor)
            rs = gs = bs = n = 0
            for y in range(y0, y1):
                rrow = rows[y]
                for x in range(x0, x1):
                    px = rrow[x]
                    rs += px[0]
                    gs += px[1]
                    bs += px[2]
                    n += 1
            row.append((rs // n, gs // n, bs // n))
        grid.append(row)
    return grid


def _components(mask, sw, sh):
    """4-connected components of 1-pixels. Discovery order = row-major."""
    seen = [[False] * sw for _ in range(sh)]
    blobs = []
    for y in range(sh):
        for x in range(sw):
            if mask[y][x] and not seen[y][x]:
                stack = [(x, y)]
                seen[y][x] = True
                pts = []
                while stack:
                    cx, cy = stack.pop()
                    pts.append((cx, cy))
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy),
                                   (cx, cy - 1), (cx, cy + 1)):
                        if (0 <= nx < sw and 0 <= ny < sh
                                and mask[ny][nx] and not seen[ny][nx]):
                            seen[ny][nx] = True
                            stack.append((nx, ny))
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                blobs.append({
                    "pts": pts, "n": len(pts),
                    "x0": min(xs), "x1": max(xs),
                    "y0": min(ys), "y1": max(ys),
                })
    return blobs


def _face_from_blob(b, grid, sw, sh, factor):
    bw = b["x1"] - b["x0"] + 1
    bh = b["y1"] - b["y0"] + 1
    if not (_MIN_BLOB <= b["n"] <= _MAX_BLOB):
        return None
    fill = b["n"] / (bw * bh)
    if fill < _FILL_MIN:
        return None
    aspect = bw / bh
    if not (_ASPECT_MIN <= aspect <= _ASPECT_MAX):
        return None

    # eye band. dark/bright masks are band-local grids: column 0 is at
    # b.x0, row 0 at by0. cluster coords are local; convert on output.
    by0 = b["y0"] + int(bh * _EYE_BAND[0])
    by1 = b["y0"] + int(bh * _EYE_BAND[1])
    band_lums = []
    for y in range(by0, by1 + 1):
        for x in range(b["x0"], b["x1"] + 1):
            band_lums.append(_lum(grid[y][x]))
    if len(band_lums) < 10:
        return None
    band_lums.sort()
    med = band_lums[len(band_lums) // 2]

    def _mask(condition):
        return [[1 if condition(grid[y][x]) else 0
                 for x in range(b["x0"], b["x1"] + 1)]
                for y in range(by0, by1 + 1)]

    dclusters = _components(_mask(
        lambda px: _lum(px) < med - _LUM_DELTA), bw, by1 - by0 + 1)
    dclusters = [c for c in dclusters
                 if _MIN_EYE_CLUSTER <= c["n"] <= _MAX_EYE_CLUSTER]
    if len(dclusters) < 2:
        return None

    # best eye pair: plausible separation, vertical alignment, similar size
    best, best_penalty = None, None
    for i in range(len(dclusters)):
        for j in range(i + 1, len(dclusters)):
            a, c = dclusters[i], dclusters[j]
            if a["x0"] > c["x0"]:
                a, c = c, a
            ax = (a["x0"] + a["x1"]) / 2
            ay = (a["y0"] + a["y1"]) / 2
            cx = (c["x0"] + c["x1"]) / 2
            cy = (c["y0"] + c["y1"]) / 2
            sep = (cx - ax) / bw
            if not (_PAIR_XMIN <= sep <= _PAIR_XMAX):
                continue
            dy = abs(ay - cy) / bh
            if dy > _PAIR_DYMAX:
                continue
            wa, wc = a["x1"] - a["x0"] + 1, c["x1"] - c["x0"] + 1
            wpenalty = abs(wa - wc) / max(wa, wc)
            penalty = dy + wpenalty
            if best_penalty is None or penalty < best_penalty:
                best_penalty, best = penalty, (a, c)
    if best is None:
        return None

    bclusters = _components(_mask(
        lambda px: _lum(px) > med + _LUM_DELTA), bw, by1 - by0 + 1)

    eyes = {}
    for side, cl in (("left", best[0]), ("right", best[1])):
        px = (cl["x0"] + cl["x1"]) / 2
        py = (cl["y0"] + cl["y1"]) / 2
        sc = _sclera_for(px, py, bclusters)
        if sc is None:
            return None
        sx = (sc["x0"] + sc["x1"]) / 2
        sy = (sc["y0"] + sc["y1"]) / 2
        half_w = max(1.0, (sc["x1"] - sc["x0"] + 1) / 2)
        half_h = max(1.0, (sc["y1"] - sc["y0"] + 1) / 2)
        eyes[side] = {
            "pupil": [round((b["x0"] + px) * factor, 1),
                      round((by0 + py) * factor, 1)],
            "gaze": [round((px - sx) / half_w, 3),
                     round((py - sy) / half_h, 3)],
        }

    dx = (eyes["left"]["gaze"][0] + eyes["right"]["gaze"][0]) / 2
    dy = (eyes["left"]["gaze"][1] + eyes["right"]["gaze"][1]) / 2
    return {
        "bbox": [b["x0"] * factor, b["y0"] * factor,
                 (b["x1"] - b["x0"] + 1) * factor,
                 (b["y1"] - b["y0"] + 1) * factor],
        "eyes": eyes,
        "gaze": [round(dx, 3), round(dy, 3)],
        "class": _classify(dx, dy),
    }


def _sclera_for(px, py, bclusters):
    """Bright cluster whose bbox contains the pupil; else nearest."""
    containing = [c for c in bclusters
                  if c["x0"] <= px <= c["x1"] and c["y0"] <= py <= c["y1"]]
    if containing:
        return min(containing, key=lambda c: (
            ((c["x0"] + c["x1"]) / 2 - px) ** 2
            + ((c["y0"] + c["y1"]) / 2 - py) ** 2, c["x0"]))
    if bclusters:
        return min(bclusters, key=lambda c: (
            ((c["x0"] + c["x1"]) / 2 - px) ** 2
            + ((c["y0"] + c["y1"]) / 2 - py) ** 2, c["x0"]))
    return None


def _classify(dx, dy):
    h = "left" if dx < -_CLASS_T else ("right" if dx > _CLASS_T else "center")
    v = "up" if dy < -_CLASS_T else ("down" if dy > _CLASS_T else "center")
    if h != "center":
        return h
    if v != "center":
        return v
    return "center"
