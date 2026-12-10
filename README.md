# gazemark

Classical, pixel-based gaze-direction estimation with **no third-party runtime dependencies**. Python standard library engine, vanilla JavaScript client, fully offline apart from requests to its own loopback server.

The engine estimates coarse `left`, `right`, `up`, `down`, or `center` classes and a normalized pupil-offset vector. It does not estimate a calibrated 3D gaze ray or identify a product being viewed.

## How it works

All detection and measurement code lives in `gazemark/detect.py`:

1. Decode PNG frames using the handwritten standard-library PNG reader.
2. Find candidate faces using RGB skin thresholds and connected components.
3. Filter candidates by size, aspect ratio and pixel fill.
4. Search an approximate eye band for dark pupil clusters and bright sclera clusters.
5. Calculate normalized pupil offsets and assign a direction class.

The browser decodes a user-selected video, samples frames using a canvas, and sends PNGs to the local engine. Python does not need a video codec. No CDN, external API, installation build step or internet connection is required at runtime.

## Run on Windows

Install Python 3, then run this command from the repository root in PowerShell:

```powershell
python -m gazemark.server 8090
```

Open **http://127.0.0.1:8090** in a browser. Select PNG frames or a sample video. The client shows per-frame detections, gaze overlays and an aggregate direction mix. Stop the server with `Ctrl+C`.

No `pip install` or virtual environment is needed. On macOS/Linux, use `python3` if that is the installed interpreter name.

## Test inputs

The included `fixtures/frames/` PNG files are procedurally drawn cartoons, with labels in `ground_truth.json`. To regenerate them:

```powershell
python fixtures/gen_frames.py
```

Regeneration overwrites the checked-in fixture files. Use the existing PNGs directly for the offline demo if regeneration is unnecessary.

`samples/` contains `purpose-fictional-superm.mp4` and `purpose-fictional-superm (1).mp4`. Both are approximately 10 seconds, 854x480, H.264. Select either file in the browser client. They are qualitative examples without verified gaze labels, not an accuracy benchmark; concealed faces may produce no detections.

The fixture generator creates still images. No animated-video generator or 100-run accessory benchmark is currently included.

## Video execution results

A run on the two included fictional sample clips is recorded in `results/video_benchmark.json`. These inputs have no verified face or gaze labels, so the results are not accuracy measurements. Clips with concealed faces cannot establish eye-gaze performance, and any detections may be false positives.

| Input | Sampled frames | Candidate outputs |
|---|---:|---:|
| `purpose-fictional-superm.mp4` | 20 | 92 |
| `purpose-fictional-superm (1).mp4` | 20 | 241 |

Both processing runs completed successfully. Candidate outputs are repeated per-frame hypotheses, not unique people or confirmed faces. The new clips conceal faces, so these counts must not be called successful gaze detections. No accuracy percentage can be calculated without independent labels.

The optional runner uses Python's standard library plus locally installed FFmpeg and FFprobe for video decoding. These command-line tools are needed only for this batch test, not for the browser app:

```powershell
python tools/benchmark_videos.py "samples/purpose-fictional-superm.mp4" "samples/purpose-fictional-superm (1).mp4" --out results/local_video_benchmark.json
```

See `results/README.md` for the sampling protocol and measured counts.

## Tests and accuracy limits

```powershell
python -m unittest discover -s tests -v
```

The 12 generated fixture frames contain 18 labelled cartoon faces. Tests check face detection, gaze classes, normalized offsets, repeated-result determinism, PNG handling and the local API. Fixture detection gates are at least 95% face recall with zero false positives, at least 95% class accuracy among detected faces, and at least 90% vectors within 0.15 per axis.

These tests are not 100 independent shopper trials and do not demonstrate greater-than-95% product-gaze accuracy or accessory robustness. Labels and drawings are constructed for this heuristic's synthetic domain.

One test compares regenerated PNG bytes exactly. On the tested Windows Python 3.14.4 / zlib-ng runtime, **22 of 23 tests pass**: `test_deterministic_regeneration` fails because PNG compression differs from the checked-in files. Decoded pixels are identical in the original comparison. This byte-portability failure is separate from deterministic analysis of identical input bytes.

Tests regenerate fixtures, so run them in a disposable copy if you need to preserve the working tree exactly.

## Limitations

- Skin-colored products, shelves and backgrounds can be mistaken for faces.
- Fixed eye-band geometry is fragile under head rotation, shadows and accessories.
- Dark glasses can be mistaken for pupils; automatic eye-occlusion detection is not validated.
- Small or blurred faces may have too few pupil pixels for eye-gaze measurement.
- A coarse direction class is not a fixation, a shelf-bin label or a calibrated visual axis.
- Results on the included cartoons do not establish performance on other input distributions.

## Local API

- `GET /`: browser client.
- `POST /api/frame`: raw PNG body; returns analysis JSON.
- Errors: 400 for empty input or unsupported query parameters, 413 for bodies over 8 MB, 422 for invalid PNG data.

The server binds to `127.0.0.1`. Submitted frames are analyzed in memory and not persisted by the frame API. There are no external network calls.
