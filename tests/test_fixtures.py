import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

FRAMES = os.path.join(ROOT, "fixtures", "frames")


def _ensure_fixtures():
    if not os.path.isfile(os.path.join(FRAMES, "ground_truth.json")):
        subprocess.run([sys.executable,
                        os.path.join(ROOT, "fixtures", "gen_frames.py")],
                       check=True, capture_output=True)


class TestFixtureGenerator(unittest.TestCase):
    def setUp(self):
        _ensure_fixtures()
        with open(os.path.join(FRAMES, "ground_truth.json")) as f:
            self.gt = json.load(f)

    def test_deterministic_regeneration(self):
        """Same seed must produce byte-identical fixtures, forever."""
        before = {}
        for name in sorted(os.listdir(FRAMES)):
            with open(os.path.join(FRAMES, name), "rb") as f:
                before[name] = f.read()
        subprocess.run([sys.executable,
                        os.path.join(ROOT, "fixtures", "gen_frames.py")],
                       check=True, capture_output=True)
        for name, data in before.items():
            with open(os.path.join(FRAMES, name), "rb") as f:
                self.assertEqual(f.read(), data, "%s changed on re-run" % name)

    def test_ground_truth_self_consistent(self):
        """GT class must follow the engine's thresholds applied to the
        expected (estimable) gaze vector."""
        from gazemark.detect import _CLASS_T
        for fr in self.gt["frames"]:
            for g in fr["faces"]:
                dx, dy = g["expected_gaze"]
                if dx < -_CLASS_T:
                    klass = "left"
                elif dx > _CLASS_T:
                    klass = "right"
                elif dy < -_CLASS_T:
                    klass = "up"
                elif dy > _CLASS_T:
                    klass = "down"
                else:
                    klass = "center"
                self.assertEqual(klass, g["class"], fr["file"])

    def test_empty_frames_exist(self):
        empty = [fr for fr in self.gt["frames"] if not fr["faces"]]
        self.assertGreaterEqual(len(empty), 3)


if __name__ == "__main__":
    unittest.main()
