#!/usr/bin/env python3
"""Generate synthetic minimarket frames with known gaze ground truth.

Deterministic: seeded LCG, fixed parameters. Two runs produce
byte-identical PNGs and identical ground_truth.json.

Each frame: gray-blue shelf background + 0..3 synthetic faces (skin
ellipse, white sclera ellipses, dark pupils offset by a parameterized
gaze vector). Ground truth records, per face: bbox, the raw gaze
parameter, the *estimable* normalized gaze (what a correct pupil-vs-
sclera measurement must recover, since the pupil cannot leave the
sclera), and the gaze class using the engine's thresholds.

Run:  python3 fixtures/gen_frames.py   (writes fixtures/frames/)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gazemark.pngio import write_png          # noqa: E402
from gazemark.detect import _CLASS_T          # noqa: E402

W, H = 640, 480
N_FRAMES = 12
SEED = 20261025

SKIN_TONES = [(222, 172, 134), (198, 148, 112), (150, 95, 70)]
SHELF = [(96, 104, 116), (118, 126, 138), (140, 148, 158)]
FLOOR = (70, 74, 82)
SCLERA = (250, 250, 250)
PUPIL = (18, 16, 16)


def _lcg(seed):
    state = seed

    def nxt():
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF
    return nxt


def _draw_ellipse(img, cx, cy, rx, ry, color):
    x0, x1 = max(0, int(cx - rx) - 1), min(W, int(cx + rx) + 2)
    y0, y1 = max(0, int(cy - ry) - 1), min(H, int(cy + ry) + 2)
    for y in range(y0, y1):
        for x in range(x0, x1):
            dx = (x - cx) / rx
            dy = (y - cy) / ry
            if dx * dx + dy * dy <= 1.0:
                img[y][x] = color


def _draw_shelves(img, rnd):
    for y in range(H):
        for x in range(W):
            img[y][x] = FLOOR
    for row_i, sy in enumerate(range(40, H - 60, 90)):
        tone = SHELF[row_i % len(SHELF)]
        for y in range(sy, min(H, sy + 62)):
            for x in range(W):
                img[y][x] = tone
        # shelf items: darker boxes, seeded, non-skin colors
        x = int(rnd() * 40)
        while x < W - 20:
            bw = 14 + int(rnd() * 18)
            bh = 16 + int(rnd() * 22)
            shade = 40 + int(rnd() * 30)
            for y in range(sy + 4, min(sy + 58, sy + 4 + bh)):
                for bx in range(x, min(W, x + bw)):
                    img[y][bx] = (shade, shade + 4, shade + 10)
            x += bw + 4 + int(rnd() * 10)


def _draw_face(img, rnd, fi, face_i, placed):
    """Draw one face; retry placement until its bbox misses all placed
    bboxes (overlapping people merge into one skin blob - that is
    tracking work, out of scope for the single-frame foundation)."""
    while True:
        fw = 92 + int(rnd() * 60)
        fh = int(fw * (1.15 + rnd() * 0.25))
        cx = 70 + rnd() * (W - 140)
        cy = 110 + rnd() * (H - 200)
        fx, fy = int(cx - fw / 2), int(cy - fh / 2)
        box = (fx, fy, fx + fw, fy + fh)
        if all(box[2] < p[0] or box[0] > p[2]
               or box[3] < p[1] or box[1] > p[3] for p in placed):
            placed.append(box)
            break
    tone = SKIN_TONES[(fi + face_i) % len(SKIN_TONES)]
    _draw_ellipse(img, cx, cy, fw / 2, fh / 2, tone)

    eye_y = fy + 0.42 * fh
    hs = 0.11 * fw          # sclera halfwidth
    hv = 0.045 * fh         # sclera halfheight
    pr = 0.035 * fw         # pupil radius
    raw_dx = round(rnd() * 1.8 - 0.9, 3)
    raw_dy = round(rnd() * 1.8 - 0.9, 3)
    faces_gt = []
    for side in (-1, 1):
        ex = cx + side * 0.20 * fw
        _draw_ellipse(img, ex, eye_y, hs, hv, SCLERA)
        px = ex + raw_dx * (hs - pr)
        py = eye_y + raw_dy * (hv - pr)
        _draw_ellipse(img, px, py, pr, pr, PUPIL)

    # what a correct pupil-vs-sclera measurement recovers
    est_dx = raw_dx * (hs - pr) / hs
    est_dy = raw_dy * (hv - pr) / hv
    if est_dx < -_CLASS_T:
        klass = "left"
    elif est_dx > _CLASS_T:
        klass = "right"
    elif est_dy < -_CLASS_T:
        klass = "up"
    elif est_dy > _CLASS_T:
        klass = "down"
    else:
        klass = "center"
    faces_gt.append({
        "bbox": [fx, fy, fw, fh],
        "raw_gaze": [raw_dx, raw_dy],
        "expected_gaze": [round(est_dx, 3), round(est_dy, 3)],
        "class": klass,
        "eye_y": round(eye_y, 1),
        "sclera_halfwidth": round(hs, 2),
    })
    return faces_gt


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames")
    os.makedirs(out, exist_ok=True)
    rnd = _lcg(SEED)
    gt = {"seed": SEED, "width": W, "height": H, "frames": []}
    for fi in range(N_FRAMES):
        img = [[None] * W for _ in range(H)]
        _draw_shelves(img, rnd)
        n_faces = fi % 4  # 0,1,2,3,0,1,... frames 0,4,8 are empty
        faces = []
        placed = []
        for face_i in range(n_faces):
            faces.extend(_draw_face(img, rnd, fi, face_i, placed))
        path = os.path.join(out, "frame_%03d.png" % fi)
        write_png(path, W, H, img)
        gt["frames"].append({"file": "frame_%03d.png" % fi, "faces": faces})
    with open(os.path.join(out, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=2, sort_keys=True)
    total = sum(len(fr["faces"]) for fr in gt["frames"])
    print("wrote %d frames, %d faces -> %s" % (N_FRAMES, total, out))


if __name__ == "__main__":
    main()
