#!/usr/bin/env python3
"""Offline video benchmark for gazemark.detect.analyze. Stdlib only.

Decodes sampled frames with the external ffmpeg/ffprobe CLI (no Python
video library), mirroring the www/app.js client pipeline: width capped
at 640, height scaled with aspect preserved, rgb24 rows, time sampling
at 2 fps (0, 0.5, ... below duration), hard cap of 400 frames.

Parity note: the browser client seeks exact timestamps (0, 0.5, ...);
here ffmpeg's fps filter picks the decoded frame nearest each output
slot, so the decoded sample interval is approximate. Frame *values*
also differ (ffmpeg scaler vs canvas drawImage). This runner measures
the engine, not browser-exact reproduction.

Privacy: per-frame records hold a timestamp, a candidate count and
class counts ONLY. No boxes, landmarks, gaze vectors or imagery are
written. Source videos are never copied into the repository.

Usage:
    python tools/benchmark_videos.py PATH [PATH ...] [--out FILE]
    python tools/benchmark_videos.py --self-check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from gazemark import detect  # noqa: E402

FPS = 2.0          # matches UI default (2 fps)
MAX_W = 640        # matches UI MAX_W
MAX_FRAMES = 400   # matches UI MAX_FRAMES
SCHEMA = "gazemark-video-benchmark/1"
DISCLAIMER = (
    "Unlabeled execution statistics only. 'candidates' are heuristic "
    "skin-tone blob detections from gazemark.detect.analyze, not true "
    "face counts; 'classes' are that classifier's outputs, not gaze "
    "ground truth or accuracy. Non-zero counts on fictional clips are "
    "not correct face or gaze evidence; no labeled evaluation is "
    "claimed."
)


class BenchmarkError(Exception):
    """Fatal input/decoder/consistency failure. Never silently empty."""


# --- helpers ---------------------------------------------------------

def js_round(v):
    """Math.round semantics (half away from even), to match app.js scaling."""
    return math.floor(v + 0.5)


def scaled_dims(w, h, max_w=MAX_W):
    """UI parity: scale = min(1, MAX_W/vw), round both, never upscale."""
    scale = min(1.0, max_w / w)
    return js_round(w * scale), js_round(h * scale)


def timestamps(duration, fps=FPS, cap=MAX_FRAMES):
    """0, 1/fps, ... while t <= duration, capped. UI sampling rule."""
    out = []
    t = 0.0
    while t <= duration and len(out) < cap:
        out.append(round(t, 6))
        t += 1.0 / fps
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_rows(buf, w, h):
    """rgb24 frame bytes -> rows of (r,g,b) tuples for detect.analyze."""
    stride = w * 3
    if len(buf) != stride * h:
        raise BenchmarkError(f"frame buffer {len(buf)}B != {stride*h}B")
    mv = memoryview(buf)
    return [[tuple(mv[y * stride + x:y * stride + x + 3])
             for x in range(0, stride, 3)] for y in range(h)]


# --- external tools --------------------------------------------------

def _tool(name):
    exe = shutil.which(name)
    if not exe:
        raise BenchmarkError(f"{name} not found on PATH")
    return exe


def _version(exe):
    r = subprocess.run([exe, "-version"], capture_output=True, text=True)
    if r.returncode != 0:
        raise BenchmarkError(f"{exe} -version exited {r.returncode}")
    return r.stdout.splitlines()[0].strip()


def probe(path, ffprobe):
    """ffprobe -> (duration_s, width, height, argv, exit)."""
    argv = [ffprobe, "-v", "error", "-print_format", "json",
            "-show_entries", "stream=codec_type,width,height,duration"
            ":format=duration,size", str(path)]
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        raise BenchmarkError(
            f"ffprobe exited {r.returncode} for {path}: {r.stderr.strip()}")
    data = json.loads(r.stdout)
    stream = next((s for s in data.get("streams", [])
                   if s.get("codec_type") == "video"), None)
    if not stream:
        raise BenchmarkError(f"no video stream in {path}")
    duration = stream.get("duration") or data.get("format", {}).get("duration")
    if duration is None:
        raise BenchmarkError(f"no duration reported for {path}")
    w, h = stream.get("width"), stream.get("height")
    if not w or not h:
        raise BenchmarkError(f"no dimensions reported for {path}")
    return float(duration), int(w), int(h), argv, 0


def decode(path, sw, sh, ffmpeg, fps=FPS, cap=MAX_FRAMES, log=print):
    """Yield rgb24 frame byte-buffers at fps via ffmpeg. Exits nonzero
    on decoder failure, zero frames, or a truncated final frame."""
    argv = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
            "-an", "-sn", "-dn",
            "-vf", f"fps={fps:g},scale={sw}:{sh}:flags=bilinear",
            "-pix_fmt", "rgb24", "-frames:v", str(cap),
            "-f", "rawvideo", "pipe:1"]
    frame_size = sw * sh * 3
    frames = []
    with tempfile.TemporaryFile() as errf:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=errf)
        try:
            buf = bytearray(frame_size)
            mv = memoryview(buf)
            while len(frames) < cap:
                got = 0
                while got < frame_size:
                    n = proc.stdout.readinto(mv[got:])
                    if not n:
                        break
                    got += n
                if got == 0:
                    break
                if got < frame_size:
                    raise BenchmarkError(
                        f"{path}: truncated final frame ({got}/{frame_size}B)")
                frames.append(bytes(buf))
                if len(frames) % 25 == 0:
                    log(f"    decoded {len(frames)} frames")
        finally:
            proc.stdout.close()
            rc = proc.wait()
            errf.seek(0)
            err = errf.read().decode("utf-8", "replace").strip()
    if rc != 0:
        raise BenchmarkError(
            f"ffmpeg exited {rc} for {path}: {err[-500:] or 'no stderr'}")
    if not frames:
        raise BenchmarkError(f"ffmpeg decoded 0 frames for {path}: "
                             f"{err[-500:] or 'no stderr'}")
    return frames, argv, rc, err


# --- measurement -----------------------------------------------------

def measure_frame(w, h, rows):
    """Run the ORIGINAL engine once; return (count, class counts, seconds)."""
    t0 = time.perf_counter()
    result = detect.analyze(w, h, rows)
    dt = time.perf_counter() - t0
    faces = result.get("faces", [])
    return len(faces), Counter(f["class"] for f in faces), dt


def aggregate(frame_records):
    totals = Counter()
    candidates = 0
    nonempty = 0
    for fr in frame_records:
        candidates += fr["candidates"]
        if fr["candidates"]:
            nonempty += 1
        totals.update(fr["classes"])
    return {
        "total_frames": len(frame_records),
        "nonempty_frames": nonempty,
        "candidates_total": candidates,
        "direction_counts": dict(sorted(totals.items())),
    }


def timing(times):
    return {
        "min": round(min(times), 6),
        "median": round(statistics.median(times), 6),
        "max": round(max(times), 6),
        "total": round(sum(times), 6),
    }


def process(path, ffprobe, ffmpeg, log=print):
    path = Path(path)
    if not path.is_file():
        raise BenchmarkError(f"input not found: {path}")

    log(f"  probing {path}")
    duration, w, h, probe_argv, probe_rc = probe(path, ffprobe)
    sw, sh = scaled_dims(w, h)
    expected = len(timestamps(duration))
    log(f"  {w}x{h} @ {duration:.3f}s -> sample {sw}x{sh}, "
        f"expect ~{expected} frames (cap {MAX_FRAMES})")

    log(f"  decoding (fps={FPS:g}, scale {sw}x{sh})")
    t0 = time.perf_counter()
    bufs, ff_argv, ff_rc, ff_err = decode(path, sw, sh, ffmpeg, log=log)
    decode_s = time.perf_counter() - t0

    frame_records = []
    times = []
    slots = timestamps(duration)
    for i, buf in enumerate(bufs):
        n, classes, dt = measure_frame(sw, sh, to_rows(buf, sw, sh))
        times.append(dt)
        frame_records.append({
            "t": slots[i] if i < len(slots) else round(i / FPS, 6),
            "candidates": n,
            "classes": dict(sorted(classes.items())),
        })

    if len(bufs) != expected:
        log(f"  note: decoded {len(bufs)} frames vs {expected} expected "
            f"from duration (fps-filter boundary frames differ; "
            f"interval approximate by design)")

    record = {
        "source": str(path),
        "filename": path.name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "duration_s": round(duration, 6),
        "width": w,
        "height": h,
        "sampled_width": sw,
        "sampled_height": sh,
        "expected_frames": expected,
        "frames": frame_records,
        "aggregates": aggregate(frame_records),
        "timing_analyze_s": timing(times),
        "decode_seconds": round(decode_s, 3),
        "commands": {
            "ffprobe": {"argv": probe_argv, "exit": probe_rc},
            "ffmpeg": {"argv": ff_argv, "exit": ff_rc},
        },
    }
    agg = record["aggregates"]
    log(f"  done: {agg['total_frames']} frames, "
        f"{agg['nonempty_frames']} nonempty, "
        f"{agg['candidates_total']} candidates in {decode_s:.1f}s decode")
    if ff_err:
        log(f"  ffmpeg stderr: {ff_err[:300]}")
    return record


# --- self-check (pure logic, no ffmpeg, no fixtures) -----------------

def self_check():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'} {name}")
        ok = ok and cond

    r = aggregate([
        {"candidates": 2, "classes": {"left": 1, "center": 1}},
        {"candidates": 0, "classes": {}},
        {"candidates": 1, "classes": {"left": 1}},
    ])
    check("aggregate totals", r == {
        "total_frames": 3, "nonempty_frames": 2,
        "candidates_total": 3,
        "direction_counts": {"center": 1, "left": 2}})
    check("timing stats", timing([1.0, 2.0, 3.0, 4.0]) ==
          {"min": 1.0, "median": 2.5, "max": 4.0, "total": 10.0})
    check("scale down 854x480", scaled_dims(854, 480) == (640, 360))
    check("scale down 1270x720", scaled_dims(1270, 720) == (640, 363))
    check("no upscale 320x240", scaled_dims(320, 240) == (320, 240))
    check("js half-up rounding", scaled_dims(1280, 719) == (640, 360))
    ts = timestamps(1.2)
    check("timestamps 0..duration", ts == [0.0, 0.5, 1.0])
    check("timestamp cap", len(timestamps(1000.0)) == MAX_FRAMES
          and timestamps(1000.0)[-1] == round((MAX_FRAMES - 1) / FPS, 6))
    check("rgb24 to_rows", to_rows(bytes([1, 2, 3, 4, 5, 6,
                                          7, 8, 9, 10, 11, 12]),
                                   2, 2) ==
          [[(1, 2, 3), (4, 5, 6)], [(7, 8, 9), (10, 11, 12)]])
    gray = [[(128, 128, 128)] * 32 for _ in range(32)]
    res = detect.analyze(32, 32, gray)
    check("engine import + solid frame", res["width"] == 32
          and res["height"] == 32 and res["faces"] == [])
    print("self-check", "PASS" if ok else "FAIL")
    return 0 if ok else 2


# --- main ------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Benchmark gazemark.detect.analyze over video files "
                    "via external ffmpeg/ffprobe. Counts only; no "
                    "imagery recorded.")
    ap.add_argument("paths", nargs="*", help="video file(s) to process")
    ap.add_argument("--out", default=str(REPO_ROOT / "results"
                                         / "video_benchmark.json"),
                    help="output JSON path (log written next to it)")
    ap.add_argument("--self-check", action="store_true",
                    help="run builtin aggregate-logic asserts and exit")
    args = ap.parse_args(argv)

    if args.self_check:
        return self_check()
    if not args.paths:
        ap.error("at least one input path is required (or --self-check)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log")

    detect_py = REPO_ROOT / "gazemark" / "detect.py"
    runner_py = Path(__file__).resolve()

    lines = []

    def log(msg):
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        lines.append(f"[{stamp}] {msg}")
        print(msg, file=sys.stderr, flush=True)

    try:
        ffmpeg, ffprobe = _tool("ffmpeg"), _tool("ffprobe")
        log(f"benchmark start; {len(args.paths)} input(s); "
            f"out={out}")
        t0 = time.perf_counter()
        records = []
        for p in args.paths:
            log(f"input: {p}")
            records.append(process(p, ffprobe, ffmpeg, log=log))
        wall = time.perf_counter() - t0

        all_frames = [fr for r in records for fr in r["frames"]]
        doc = {
            "schema": SCHEMA,
            "generated_utc": datetime.now(timezone.utc)
                                     .isoformat(timespec="seconds"),
            "disclaimer": DISCLAIMER,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "ffmpeg": _version(ffmpeg),
                "ffprobe": _version(ffprobe),
                "engine": "gazemark.detect.analyze (unmodified)",
                "detect_sha256": sha256_file(detect_py),
                "detect_path": "gazemark/detect.py",
                "runner_sha256": sha256_file(runner_py),
            },
            "runner_config": {
                "fps": FPS,
                "max_width": MAX_W,
                "max_frames": MAX_FRAMES,
                "pix_fmt": "rgb24",
                "scale": "bilinear, aspect preserved, never upscale; "
                         "dimensions = round(dim * min(1, 640/w))",
                "sampling": "time slots 0, 0.5, ... while t <= duration, "
                            "capped at 400 (UI parity). ffmpeg's fps "
                            "filter picks the nearest decoded frame per "
                            "slot: decoded sample interval approximate, "
                            "frame content differs from browser seek + "
                            "canvas drawImage; not seek-exact parity",
                "recorded_per_frame": "timestamp, candidate count, class "
                                      "counts only; no boxes, landmarks, "
                                      "gaze vectors or imagery",
            },
            "summary": {**aggregate(all_frames),
                        "inputs": len(records),
                        "wall_seconds": round(wall, 3)},
            "inputs": records,
        }
        out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {out}")
    except BenchmarkError as e:
        log(f"BENCHMARK FAILED: {e}")
        lines.append(f"[exit] 1")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"FAILED: {e}", file=sys.stderr)
        return 1

    lines.append("[exit] 0")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"benchmark ok in {wall:.1f}s; log={log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
