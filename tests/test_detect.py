import json
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from gazemark.pngio import read_png          # noqa: E402
from gazemark.detect import analyze          # noqa: E402
from tests.test_fixtures import _ensure_fixtures  # noqa: E402

FRAMES = os.path.join(ROOT, "fixtures", "frames")

# gates the foundation must clear on synthetic ground truth
DETECTION_MIN = 0.95     # fraction of true faces found
FALSE_POS_MAX = 0        # no invented faces, ever
CLASS_ACC_MIN = 0.95     # correct gaze class among detected faces
EST_TOL = 0.15           # |est - expected| per axis, both axes
EST_ACC_MIN = 0.90


def _load():
    _ensure_fixtures()
    with open(os.path.join(FRAMES, "ground_truth.json")) as f:
        return json.load(f)


def _contains(box, x, y):
    return box[0] <= x <= box[0] + box[2] and box[1] <= y <= box[1] + box[3]


class TestDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt = _load()
        cls.results = {}
        for fr in cls.gt["frames"]:
            w, h, rows = read_png(os.path.join(FRAMES, fr["file"]))
            cls.results[fr["file"]] = analyze(w, h, rows)

    def _evaluate(self):
        detected = class_ok = est_ok = total = false_pos = 0
        for fr in self.gt["frames"]:
            faces = self.results[fr["file"]]["faces"]
            for f in faces:
                cx = f["bbox"][0] + f["bbox"][2] / 2
                cy = f["bbox"][1] + f["bbox"][3] / 2
                if not any(_contains(g["bbox"], cx, cy) for g in fr["faces"]):
                    false_pos += 1
            for g in fr["faces"]:
                total += 1
                gcx = g["bbox"][0] + g["bbox"][2] / 2
                gcy = g["bbox"][1] + g["bbox"][3] / 2
                m = [f for f in faces if _contains(f["bbox"], gcx, gcy)]
                if not m:
                    continue
                detected += 1
                f = m[0]
                if f["class"] == g["class"]:
                    class_ok += 1
                if (abs(f["gaze"][0] - g["expected_gaze"][0]) <= EST_TOL
                        and abs(f["gaze"][1] - g["expected_gaze"][1]) <= EST_TOL):
                    est_ok += 1
        return detected, class_ok, est_ok, total, false_pos

    def test_detection_rate(self):
        d, _, _, t, _ = self._evaluate()
        self.assertGreaterEqual(d / t, DETECTION_MIN,
                                "detected %d/%d" % (d, t))

    def test_no_false_faces(self):
        _, _, _, _, fp = self._evaluate()
        self.assertLessEqual(fp, FALSE_POS_MAX, "%d false positives" % fp)

    def test_class_accuracy(self):
        d, c, _, _, _ = self._evaluate()
        self.assertGreaterEqual(c / d, CLASS_ACC_MIN,
                                "class %d/%d" % (c, d))

    def test_gaze_vector_accuracy(self):
        d, _, e, _, _ = self._evaluate()
        self.assertGreaterEqual(e / d, EST_ACC_MIN,
                                "est ±%.2f: %d/%d" % (EST_TOL, e, d))

    def test_empty_frames_find_nothing(self):
        for fr in self.gt["frames"]:
            if not fr["faces"]:
                self.assertEqual(
                    len(self.results[fr["file"]]["faces"]), 0, fr["file"])


class TestDeterminism(unittest.TestCase):
    def test_byte_identical_results(self):
        gt = _load()
        for fr in gt["frames"][:4]:
            w, h, rows = read_png(os.path.join(FRAMES, fr["file"]))
            first = json.dumps(analyze(w, h, rows), sort_keys=True)
            for _ in range(3):
                again = json.dumps(analyze(w, h, rows), sort_keys=True)
                self.assertEqual(first, again, fr["file"])

    def test_result_schema(self):
        gt = _load()
        fr = next(f for f in gt["frames"] if f["faces"])
        w, h, rows = read_png(os.path.join(FRAMES, fr["file"]))
        res = analyze(w, h, rows)
        self.assertEqual(res["width"], w)
        self.assertEqual(res["height"], h)
        for f in res["faces"]:
            self.assertIn("bbox", f)
            self.assertIn("eyes", f)
            self.assertIn("gaze", f)
            self.assertIn(f["class"],
                          ("left", "right", "center", "up", "down"))
            for side in ("left", "right"):
                self.assertEqual(len(f["eyes"][side]["pupil"]), 2)
                self.assertEqual(len(f["eyes"][side]["gaze"]), 2)


if __name__ == "__main__":
    unittest.main()
