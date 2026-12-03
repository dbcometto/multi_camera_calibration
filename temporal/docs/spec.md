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
    step0_data/loader.py     cameras, frames with times, offset injection
    step1_tracks/tracker.py  KLT tracks per camera, track cache
    step2_splines/splines.py least-squares cubic B-spline per track, vectorised evaluation
    plots.py                 figure style (independent of pipeline/)
  scripts/
    check_data.py            load checks + offset alignment figure
    check_tracks.py          track stats + overlay and coverage figures
    check_splines.py         spline fit and held-out errors + example figure
    helpers/                 everything but each script's run steps, split by kind:
      run_config.py            shared run settings and arguments, setup_run / track_run, report_to_file
      analysis.py              computations (motion signal, track summaries, held-out test)
      reports.py               printouts
      figures.py               figures and their constants
  cache/                     gitignored: probes.json, tracks/<seq>_<cam>.npz
  results/                   figures and printed reports (.txt)
  docs/                      spec, notes, roadmap, style, process
```


## Step 0: Data (`loader.py`)
| Function | Returns / does |
|---|---|
| `load_calibration(seq, cams)` | `{cam: Camera(K, dist, R, t, pose_source="ground_truth")}` |
| `undistort_points(xy, cam)` | undistorted pixels (`P=K`); points only, never whole frames |
| `probe_video(path)` | `VideoInfo(fps, width, height, n_decoded, pos_msec)`; counts by decoding, cached in `cache/probes.json` |
| `check_videos(infos)` | raises on fps/size/timestamp mismatch, warns on count spread; returns `n_common = min(n) − drop_tail` |
| `draw_offsets(cams, fps, std, seed, max_offset)` | the injected-offsets dict: Gaussian, `\|s\| ≤ max_offset`, whole frames |
| `injection_from_frames(start_frame, fps)` | the same dict from hand-picked start frames |
| `frame_windows(injected, n_common, start_time, duration)` | `{cam: dict(start, skip, n)}` for `iter_frames` |
| `iter_frames(path, start, skip, n, drop_tail)` | yields `(k, t = k/fps, gray)`; sequential decode, no seeking |
| `is_blank(gray)` | True for Panoptic filler frames (flat gray) |

Tolerances, paths and conventions are constants in each file's CONFIG section; `scripts/helpers/run_config.py` holds the run settings shared by every script. Each check script prints to `results/<script>.txt` too.

Offset injection: camera c's local frame 0 is file frame `start_c`, so local frame k is file frame `start_c + k` and `s_c = −start_c / fps`.


## Step 1: Tracks (`tracker.py`)
| Function / class | Returns / does |
|---|---|
| `TrackSettings` | every tracking setting (defaults = CONFIG); also the cache key |
| `Tracks` | one camera, flat columns sorted by `(track_id, k)`: `track_id, k, xy, xy_undistorted, blank_k, n_rejected`; `times`, `track_rows()` |
| `track_camera(path, camera, window, fps, settings)` | one pass over the window: LK forward + backward, top-up detection, short blank runs bridged, long ones cut |
| `cached_tracks(seq, path, camera, window, fps, settings, use_cache)` | `(Tracks, from_cache)`; reuses `cache/tracks/<seq>_<cam>.npz` (compressed int32/float32) only if window, fps and settings match |
| `track_cameras(seq, paths, cameras, windows, fps, settings, use_cache)` | `({cam: Tracks}, {cam: from_cache})`, one process per camera, one OpenCV thread each |

- Shi-Tomasi corners on the first good frame, topped up every `DETECT_EVERY` good frames where no live track is within `MIN_DISTANCE`, up to `MAX_CORNERS`.
- A track ends when LK fails, the point leaves the image, or the forward–backward error exceeds `MAX_FB_ERROR` (px, full res).
- Runs of up to `MAX_BRIDGE` (2) blank frames are bridged: the next good frame is tracked from the last good one, so the track keeps its id and has no sample at the blank. A longer run ends every live track, and detection restarts after it.
- Every track is kept, static ones included; only tracks shorter than `MIN_TRACK_LENGTH` (2) are dropped.
- `DOWNSCALE` (integer, default 2) shrinks frames before tracking; positions are always full-res px.


## Step 2: Splines (`splines.py`)
| Function / class | Returns / does |
|---|---|
| `fit_track(k, points, fps, knot_spacing)` | `BSpline` of one track against local time (s): clamped uniform knots, least squares |
| `spline_rms(spline, k, points, fps)` | RMS distance (px) of samples from a spline (fit RMS, and the held-out test) |
| `fit_splines(tracks, knot_spacing, min_samples)` | `Splines` for one camera, from `xy_undistorted`; tracks under `MIN_SPLINE_SAMPLES` (4) dropped |
| `fit_cameras(tracks, knot_spacing, min_samples)` | `{cam: Splines}` (~3 s per camera, no cache) |
| `Splines` | per track: `track_id, t_first, t_last, interval, first_row, fit_rms`; per knot interval: `coefficients (P, 4, 2)`, power basis, highest power first |
| `evaluate_splines(splines, track_ids, times)` | `(..., 2)` undistorted px; ids and times broadcast; NaN outside a track's samples or for unknown ids |

- `p(t) = Σ c_j B_j(t)`, cubic B-spline basis; knots uniform over the track, at least `KNOT_SPACING` (2) frames apart, so about 2 samples per coefficient (smoothing; bandwidth ≈ fps / (2·spacing) ≈ 7.5 Hz).
- Intervals ≤ samples − 3, so short tracks stay determined (they are then interpolated).
- Stored as one cubic per interval (Taylor coefficients at its start); the interval holding `t` is `floor((t − t_first) / interval)`, then Horner.


## Planned steps (see `docs/README.md`)
- Step 3: associate tracks across cameras (SIFT at keyframes)
- Step 4: pairwise offset scan (epipolar distance)
- Step 5: least squares for offsets (`s_0 = 0`), optional bundle adjustment
