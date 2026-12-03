# Project Specification
*Written by Claude*


## Goal
Estimate each camera's clock offset `s_c` from natural scene motion, with known intrinsics and extrinsics.
- Convention: `local_time = true_time + s_c`; the reference camera (first in the list) has `s = 0`.
- The Panoptic videos are already in sync, so offsets are injected by the loader and the truth is kept for evaluation.


## Data (shared `./data`, from `scripts/download_panoptic.py`)
- CMU Panoptic `171026_pose1`, 12 HD cameras: `00_00 01 02 03 04 07 13 18 21 24 28 29`.
- 29.97 fps, 1920x1080. Partial downloads (150 MB each) give 52-65 s per camera; common window 1560 frames (52.1 s).
- Calibration JSON: `K`, `distCoef` (5), `R`, `t` (cm), with `x_cam = R*X + t`.


## Layout
```
temporal/
  timing_pipeline/
    step0_data/loader.py     cameras, frames with times, offset injection
    step1_tracks/tracker.py  KLT tracks per camera, track cache
    step2_splines/splines.py least-squares cubic B-spline per track, vectorised evaluation
    step3_association/
      geometry.py            camera pairs, F, epipolar distances, moving tracks
      association.py         per camera pair: offset scan (votes, peak); associations at any offset; scan cache
    plots.py                 figure style (independent of pipeline/)
  scripts/
    check_data.py            load checks + offset alignment figure
    check_tracks.py          track stats + overlay and coverage figures
    check_splines.py         spline fit and held-out errors + example figure
    check_associations.py    pair offsets vs truth, grid mismatch test + vote-curve figure
    helpers/                 everything but each script's run steps, split by kind:
      run_config.py            shared run settings and arguments, setup_run / track_run, report_to_file
      analysis.py              computations (motion signal, track summaries, held-out test, peak checks)
      reports.py               printouts
      figures.py               figures and their constants
  cache/                     gitignored: probes.json, tracks/<seq>_<cam>.npz, associations/ (per pair and settings)
  results/                   figures and printed reports (.txt)
  docs/                      spec, notes, roadmap, style, process
```


## Step 0: Data (`loader.py`)
| Function | Returns / does |
|---|---|
| `load_calibration(seq, cams)` | `{cam: Camera(K, dist, R, t, pose_source="ground_truth")}` |
| `undistort_points(xy, cam)` | undistorted pixels (`P=K`); points only, never whole frames |
| `probe_video(path)` | `VideoInfo(fps, width, height, n_decoded, pos_msec)`; counts by decoding, cached in `cache/probes.json` |
| `check_videos(infos)` | raises on fps/size/timestamp mismatch, warns on count spread; returns `n_common = min(n) - drop_tail` |
| `draw_offsets(cams, fps, std, seed, max_offset)` | the injected-offsets dict: Gaussian, `\|s\| <= max_offset`, whole frames |
| `injection_from_frames(start_frame, fps)` | the same dict from hand-picked start frames |
| `frame_windows(injected, n_common, start_time, duration)` | `{cam: dict(start, skip, n)}` for `iter_frames` |
| `iter_frames(path, start, skip, n, drop_tail)` | yields `(k, t = k/fps, gray)`; sequential decode, no seeking |
| `is_blank(gray)` | True for Panoptic filler frames (flat gray) |

Tolerances, paths and conventions are constants in each file's CONFIG section; `scripts/helpers/run_config.py` holds the run settings shared by every script. Each check script prints to `results/<script>.txt` too.

Offset injection: camera c's local frame 0 is file frame `start_c`, so local frame k is file frame `start_c + k` and `s_c = -start_c / fps`.


## Step 1: Tracks (`tracker.py`)
| Function / class | Returns / does |
|---|---|
| `TrackSettings` | every tracking setting (defaults = CONFIG); also the cache key |
| `Tracks` | one camera, flat columns sorted by `(track_id, k)`: `track_id, k, xy, xy_undistorted, blank_k, n_rejected`; `times`, `track_rows()` |
| `track_camera(path, camera, window, fps, settings)` | one pass over the window: LK forward + backward, top-up detection, short blank runs bridged, long ones cut |
| `cached_tracks(seq, path, camera, window, fps, settings, use_cache)` | `(Tracks, from_cache)`; reuses `cache/tracks/<seq>_<cam>.npz` (compressed int32/float32) only if window, fps and settings match |
| `track_cameras(seq, paths, cameras, windows, fps, settings, use_cache)` | `({cam: Tracks}, {cam: from_cache})`, one process per camera, one OpenCV thread each |

- Shi-Tomasi corners on the first good frame, topped up every `DETECT_EVERY` good frames where no live track is within `MIN_DISTANCE`, up to `MAX_CORNERS`.
- A track ends when LK fails, the point leaves the image, or the forward-backward error exceeds `MAX_FB_ERROR` (px, full res).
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

- `p(t) = sum_j c_j B_j(t)`, cubic B-spline basis; knots uniform over the track, at least `KNOT_SPACING` (2) frames apart, so about 2 samples per coefficient (smoothing; bandwidth ~ fps / (2 * spacing) ~ 7.5 Hz).
- Intervals <= samples - 3, so short tracks stay determined (they are then interpolated).
- Stored as one cubic per interval (Taylor coefficients at its start); the interval holding `t` is `floor((t - t_first) / interval)`, then Horner.


## Step 3: Pair offsets and associations (`geometry.py`, `association.py`)
A rough first guess, from epipolar geometry only: per camera pair, every whole-frame pair offset `delta = s_j - s_i` is tried (local frame k in i is k + delta in j), and tracks vote for the offsets where they fit.

| Function / class | Returns / does |
|---|---|
| `camera_pairs(cameras, max_angle)` | pairs `i < j` whose optical axes are within `MAX_PAIR_ANGLE` (90 deg: 41 of 66; None = all) |
| `fundamental_matrix`, `epipolar_distance`, `epipolar_distance_table` | F for undistorted px (`x_j^T F x_i = 0`); symmetric point-to-line distance (px), paired or all-against-all |
| `moving_track_ids(tracks, min_motion)` | tracks whose bounding-box diagonal is >= `MIN_MOTION` (10 px) |
| `AssociationSettings` | every scan setting (defaults = CONFIG); with the windows, frames, max offset and `TrackSettings`, the cache key |
| `scan_frames(window, max_offset, fps, settings, n_frames)` | i's frames to scan: `offset_reach` inside the window, so j has frames at every tested offset |
| `scan_pair(tracks_i, tracks_j, fundamental, frames, max_offset, settings)` | `PairOffset(offsets, votes, n_moving_i, n_moving_j)`; properties `peak_frames`, `peak` (s), `strength` |
| `associations_at(tracks_i, tracks_j, fundamental, frames, max_offset, delta, settings)` | `PairAssociations(delta, track_i, track_j, passes, overlap)`: pairs consistent at one offset (~0.3 s) |
| `cached_scan_pair(...)` | `(PairOffset, from_cache)`; `cache/associations/<seq>_<cam_i>_<cam_j>_<key hash>.npz`, one file per settings |
| `associate_cameras(seq, cameras, tracks, windows, frames, max_offset, track_settings, max_pair_angle, settings, use_cache)` | `({pair: PairOffset}, {pair: from_cache})` over the cameras in `tracks` |

- Grid: multiples of `GRID_STEP` (1 frame) within `offset_reach` = `PAIR_OFFSET_SPAN * max_offset` (60 frames: 121 offsets); moving tracks only, on both sides; every `FRAME_STRIDE`-th frame of i.
- Pass: symmetric epipolar distance under `EPIPOLAR_TOLERANCE` (4 px) + j's speed x `GRID_STEP` / 2 (`SPEED_ALLOWANCE`). Consistent at delta: passes at >= `MIN_OVERLAP` (10) frames and at half the frames both tracks span.
- Votes: each moving track of i spreads one vote over the offsets where it has a consistent partner. Peak = rough pair offset; strength = peak / mean votes.
- Track samples are compared directly (whole frames); splines are not used yet.
- Check (`check_associations.py`): 6 cameras (14 pairs), 10 s, stride 2 (~2 min cold): peak vs truth, strength, runner-up, moving tracks, associations at the peak; grid mismatch test (odd true offsets on an even grid).
- Status: 9/14 pairs exact, 12/14 within 1 frame. Camera 00_02's pairs are weak and can be wrong (00_02-00_13 peaks at +60 vs +27).


## Handoff to Step 4
- Input: `{(cam_i, cam_j): PairOffset}` from `associate_cameras` (instant from the cache once `check_associations.py` has run; same subset, frames and settings needed for a cache hit). Each holds the whole vote curve (`offsets`, `votes`), not only `peak_frames` and `strength`.
- Convention: `delta_ij = s_j - s_i` in frames (`/ fps` for s); `local_time = true_time + s`; the first camera is the reference (`s = 0`).
- Truth, for evaluation only: `setup.injected["offset_s"]`; `pair_offset_frames(injected, cam_i, cam_j)` in `scripts/helpers/analysis.py`.
- Expect: thin peaks (strength 2-4.4), wrong peaks on weak pairs (one at the grid edge), second bumps on some curves; the full curves may carry more than the peaks.
- After solving: `associations_at(..., delta = round(s_j - s_i in frames))` for each pair's track pairs (Step 5 and Step 6 need them).


## Planned steps (see `docs/roadmap.md`)
- Step 4 (next): robust least squares for offsets from the pair results (`delta_ij = s_j - s_i`, `s_0 = 0`); initialises Step 6
- Step 5: multi-view groups (union-find over the associations at the solved offsets)
- Step 6: bundle adjustment of 3D splines + offsets
