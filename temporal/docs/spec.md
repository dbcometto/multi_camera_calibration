# Project Specification
*Written by Claude*


## Goal
Estimate each camera's clock offset `s_c` from natural scene motion, with known intrinsics and extrinsics.
- Convention: `local_time = true_time + s_c`; the reference camera (first in the list) has `s = 0`.
- The Panoptic videos are already in sync, so offsets are injected by the loader and the truth is kept for evaluation.


## Data (shared `./data`, from `scripts/download_panoptic.py`)
- CMU Panoptic `171026_pose1`, 12 HD cameras: `00_00 01 02 03 04 07 13 18 21 24 28 29`.
- 29.97 fps, 1920×1080. Partial downloads (150 MB each) give 52–65 s per camera; common window 1560 frames (52.1 s).
- Calibration JSON: `K`, `distCoef` (5), `R`, `t` (cm), with `x_cam = R·X + t`.


## Layout
```
temporal/
  timing_pipeline/
    step0_data/loader.py   cameras, frames with times, offset injection
    plots.py               figure style (independent of pipeline/)
  scripts/check_data.py    load checks + offset alignment figure
  results/                 figures
  docs/                    spec, notes, roadmap, style, process
```


## Step 0: Data (`loader.py`)
| Function | Returns / does |
|---|---|
| `load_calibration(seq, cams)` | `{cam: Camera(K, dist, R, t, pose_source="ground_truth")}` |
| `undistort_points(xy, cam)` | undistorted pixels (`P=K`); points only, never whole frames |
| `probe_video(path)` | `VideoInfo(fps, width, height, n_decoded, pos_msec)`; counts by decoding, cached in `<video>.probe.json` |
| `check_videos(infos)` | raises on fps/size/timestamp mismatch, warns on count spread; returns `n_common = min(n) − drop_tail` |
| `draw_offsets(cams, fps, std, seed, max_offset)` | the injected-offsets dict: Gaussian, `\|s\| ≤ max_offset`, whole frames |
| `injection_from_frames(start_frame, fps)` | the same dict from hand-picked start frames |
| `frame_windows(injected, n_common, start_time, duration)` | `{cam: dict(start, skip, n)}` for `iter_frames` |
| `iter_frames(path, start, skip, n, drop_tail)` | yields `(k, t = k/fps, gray)`; sequential decode, no seeking |
| `is_blank(gray)` | True for Panoptic filler frames (flat gray) |

Tolerances, paths and conventions are constants in each file's CONFIG section; `check_data.py`'s CONFIG holds the run settings.

Offset injection: camera c's local frame 0 is file frame `start_c`, so local frame k is file frame `start_c + k` and `s_c = −start_c / fps`.


## Planned steps (see `README.md`)
1. KLT tracks per camera (forward–backward check)
2. Cubic spline per track
3. Associate tracks across cameras (SIFT at keyframes)
4. Pairwise offset scan (epipolar distance)
5. Least squares for offsets (`s_0 = 0`), optional bundle adjustment
