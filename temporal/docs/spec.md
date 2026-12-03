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
      descriptors.py         SIFT keypoints attached to tracks, per camera, descriptor cache
      association.py         candidate track pairs per camera pair; F and epipolar distance
    plots.py                 figure style (independent of pipeline/)
  scripts/
    check_data.py            load checks + offset alignment figure
    check_tracks.py          track stats + overlay and coverage figures
    check_splines.py         spline fit and held-out errors + example figure
    check_associations.py    descriptor coverage, candidate recall vs truth + recall and match figures
    tune_associations.py     Step 3 sweep on a fast subset: geometry-only recall ceiling + Pareto table
    helpers/                 everything but each script's run steps, split by kind:
      run_config.py            shared run settings and arguments, setup_run / track_run, report_to_file
      analysis.py              computations (motion signal, track summaries, held-out test)
      reports.py               printouts
      figures.py               figures and their constants
  cache/                     gitignored: probes.json, tracks/ and descriptors/<seq>_<cam>.npz, tuning/ (sweep)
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


## Step 3: Association (`descriptors.py`, `association.py`)
Appearance only: candidate track pairs, many-to-many and permissive (Step 4 filters by geometry and time).

| Function / class | Returns / does |
|---|---|
| `DescriptorSettings` | every description setting (defaults = CONFIG); with `TrackSettings`, the cache key |
| `Descriptors` | one camera: keypoints `k, xy, size, angle, descriptor` (sorted by `k`) and attachments `keypoint_row, track_id, offset` (sorted by keypoint) |
| `describe_camera(path, tracks, window, settings)` | one decode pass: per-track triggers, SIFT on stride frames, attach tracks to keypoints |
| `describe_cameras(seq, paths, tracks, windows, track_settings, settings, use_cache, cache_dir)` | `({cam: Descriptors}, {cam: from_cache})`, one process per camera, cached in `cache_dir` (default `cache/descriptors/`) |
| `camera_pairs(cameras, max_angle)` | pairs `i < j` whose optical axes are within `MAX_PAIR_ANGLE` (90 deg: 41 of 66) |
| `match_keypoints(descriptors_i, descriptors_j, max_time_gap)` | ratio-tested matches between keypoints within `max_time_gap` of local time |
| `transfer_tracks(...)` | track pairs behind keypoint matches, via the offsets in each keypoint's frame |
| `associate_cameras(cameras, descriptors, max_offset, max_pair_angle, transfer_tolerance, ratio, max_time_gap)` | `{(cam_i, cam_j): PairCandidates(track_i, track_j, votes, n_keypoint_matches)}` over the cameras in `descriptors` |
| `fundamental_matrix`, `epipolar_distance`, `epipolar_distance_table` | F for undistorted px (`x_j^T F x_i = 0`); symmetric point-to-line distance (px), paired or all-against-all |

- A track asks for a descriptor at its first sample, after moving `DESCRIBE_DISTANCE` (20 px), or after `MAX_DESCRIBE_GAP` (30 frames). SIFT runs every `DETECT_STRIDE` (5) frames on frames shrunk by `DOWNSCALE` (2), with `CONTRAST_THRESHOLD` (0.04) and optional CLAHE (`CLAHE_CLIP`, off), only if a track asks; a request waits for the next stride frame.
- Each asking track attaches to the keypoint nearest in keypoint sizes, within `ATTACH_RADIUS` (1 size); an unattached track asks again. The offset is stored in the keypoint's frame (rotated by -angle, divided by size), so rotation and scale between views cancel.
- Matching: each stride frame of i against j's keypoints within `2 * max_offset + MAX_DESCRIBE_GAP / fps`; Lowe's ratio (`RATIO` 0.9) against the runner-up from the best match's own frame.
- Transfer: by default (`TRANSFER_TOLERANCE` None) every attachment of the i keypoint pairs with every attachment of the j keypoint; with a tolerance (keypoint sizes), each i attachment takes only the j attachment with the nearest offset. Votes = keypoint matches per track pair; `MIN_VOTES` 1.
- Tuning (`tune_associations.py`): 6 cameras, first 10 s, one lever at a time; a geometry-only oracle (every moving track of i against every track of j at the injected offset) gives the recall ceiling, with candidates per moving track and recall against j's moving tracks as checks for accidental passes.
- The check script judges candidates against the injected offsets: consistent = median epipolar distance under 4 px; recall = share of camera i's moving tracks with a consistent candidate (relative: includes tracks j cannot see).


Status: on the tuning subset, recall is 3.9% against a geometry-only ceiling of 58-68% (notes #8); Step 3 is being reworked into a geometry-led association merged with Step 4.


## Planned steps (see `docs/roadmap.md`)
- Step 3 + 4 rework: geometry-led association inside the offset scan (appearance optional)
- Step 4: pairwise offset vote, inliers, one-to-one, sub-frame refinement
- Step 5: least squares for offsets (`s_0 = 0`)
- Step 6: multi-view groups (union-find)
- Step 7: bundle adjustment of 3D splines + offsets
