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
      association.py         per camera pair: offset scan (votes, candidate peaks); associations at any offset; scan cache
    step4_offsets/offsets.py camera offsets from the pair curves: RANSAC over spanning trees, coordinate ascent, weighted refit
    plots.py                 figure style (independent of pipeline/)
  scripts/
    check_data.py            load checks + offset alignment figure
    check_tracks.py          track stats + overlay and coverage figures
    check_splines.py         spline fit and held-out errors + example figure
    check_associations.py    pair offsets vs truth, grid mismatch test + vote-curve figure
    check_offsets.py         camera offsets vs truth, per-pair fit, triangle closures + six figures (--all-cams for 12)
    helpers/                 everything but each script's run steps, split by kind:
      run_config.py            shared run settings and arguments, setup_run / track_run / scan_run, report_to_file
      analysis.py              computations (motion signal, track summaries, held-out test, peak checks, triangles)
      reports.py               printouts
      figures.py               figures and their constants
  cache/                     gitignored: probes.json, tracks/<seq>_<cam>.npz, associations/ (per pair and settings), motion/ (per camera and window)
  results/                   figures and printed reports (.txt)
  docs/                      spec, design (choices + flowgraph), results (plain-language overview), notes, roadmap, style, process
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
| `scan_pair(tracks_i, tracks_j, fundamental, frames, max_offset, settings)` | `PairOffset(offsets, votes, n_moving_i, n_moving_j)`; properties `peak_frames`, `peak` (s), `normalized_votes` (votes / mean), `strength` (its max) |
| `PairOffset.candidate_peaks(exclusion)` | `(offsets, strengths)`: local maxima, strongest first, none within `PEAK_EXCLUSION` (3) frames of a stronger one; rank 0 = `peak_frames` |
| `associations_at(tracks_i, tracks_j, fundamental, frames, max_offset, delta, settings)` | `PairAssociations(delta, track_i, track_j, passes, overlap)`: pairs consistent at one offset (~0.3 s) |
| `cached_scan_pair(...)` | `(PairOffset, from_cache)`; `cache/associations/<seq>_<cam_i>_<cam_j>_<key hash>.npz`, one file per settings |
| `associate_cameras(seq, cameras, tracks, windows, frames, max_offset, track_settings, max_pair_angle, settings, use_cache)` | `({pair: PairOffset}, {pair: from_cache})` over the cameras in `tracks` |

- Grid: multiples of `GRID_STEP` (1 frame) within `offset_reach` = `PAIR_OFFSET_SPAN * max_offset` (60 frames: 121 offsets); moving tracks only, on both sides; every `FRAME_STRIDE`-th frame of i.
- Pass: symmetric epipolar distance under `EPIPOLAR_TOLERANCE` (4 px) + j's speed x `GRID_STEP` / 2 (`SPEED_ALLOWANCE`). Consistent at delta: passes at >= `MIN_OVERLAP` (10) frames and at half the frames both tracks span.
- Votes: each moving track of i spreads one vote over the offsets where it has a consistent partner. Peak = rough pair offset; strength = peak / mean votes.
- Track samples are compared directly (whole frames); splines are not used yet.
- Check (`check_associations.py`): `SCAN_CAMS` (6 cameras, 14 pairs), `SCAN_DURATION` (10 s), `SCAN_FRAME_STRIDE` (2) from `run_config` (~2 min cold): peak vs truth, strength, runner-up (second candidate peak), moving tracks, associations at the peak; grid mismatch test (odd true offsets on an even grid); vote-curve figure (normalized votes, 6-column grid on one shared scale, the same layout as Step 4's).
- Status: 9/14 pairs exact, 12/14 within 1 frame. Camera 00_02's pairs are weak and can be wrong (00_02-00_13 peaks at +60 vs +27). At 12 cameras (41 pairs): 24 exact, 36 within 1 frame; the 5 wrong peaks (+7 to +57 frames off) all involve 00_13 or 00_21 as j, 4 of them at the +60 grid edge.


## Step 4: Camera offsets (`offsets.py`)
From `{(cam_i, cam_j): PairOffset}` (Step 3's curves, `delta_ij = s_j - s_i` in frames), one offset per camera, `s = 0` for the first.

| Function / class | Returns / does |
|---|---|
| `OffsetSettings` | `agreement_tolerance` (2 frames), `n_hypotheses` (500), `seed` (defaults = CONFIG) |
| `fit_offsets(cams, deltas, weights)` | weighted least squares on the incidence matrix -> `{cam: frames}`; NaN for cameras the pairs do not join to the reference |
| `curve_score(result, delta)`, `score_offsets(results, offsets)` | normalized votes at an offset or array of offsets (interpolated, 0 off the grid); their sum over pairs at a set of offsets |
| `camera_scores(results, offsets, cam, trial_offsets)` | summed curve score of cam's pairs with cam at each trial offset, the others held (the ascent's step; the score-slice figure) |
| `solve_offsets(results, cams, settings)` | `OffsetSolution(cams, fps, offsets_frames, pairs {pair: PairFit}, ransac_offsets, ransac_score, score)`; `offsets` (s) |
| `PairFit` | `peak` (used), `rank` (0 = top, `REJECTED` = -1), `strength` (its weight), `curve_score`, `residual` (frames); `kept` |

- RANSAC: random spanning trees of the pairs' top peaks (Kruskal on shuffled pairs), each solved exactly; score = `score_offsets` over every pair's whole curve, so a pair whose true peak was narrowly beaten still adds almost its full strength.
- Coordinate ascent from the best tree, same score: each camera after the reference moves to its best offset on the pair grid (+/-60 frames), the others held, until a pass moves none. Trees use top peaks only, so they never place a camera whose every top peak is wrong; the ascent does.
- Refit: each pair's candidate peak nearest the ascent's offsets, if within `AGREEMENT_TOLERANCE`, else rejected; weighted least squares on those, weights = each peak's strength. Instant (0.2 s for 14 pairs).
- Check (`check_offsets.py`): the scan subset of `check_associations.py` (cache shared through `scan_run`), or `--all-cams`: per camera true / plain least squares / solved; per pair used peak, rank, curve score, residual, near truth, top-peak triangle closures (diagnostic); score before and after the ascent.
- Figures (`results/check_offsets[_all_cams]_*.png`): `curves` (every pair's normalized votes centred on the solution, shared scale), `scores` (score slice per camera), `errors` (solved vs plain per camera, zoomed in ms), `matrix` (camera x camera: Step 3 top-peak error above the diagonal, Step 4 status and residual below), `timeline` (scanned window in true time, true vs estimated), `motion` (check_data's motion traces with a third column corrected by the estimate; motion signal cached by `cached_motion_energy`).
- Status (6 cameras): every camera within 0.59 frames (19.6 ms), RMS 0.37 frames (plain least squares: 7.3 frames worst); all 14 pairs kept, 00_02-00_13 and 00_02-00_21 at their 2nd and 3rd peaks (+28, +44; truth +27, +43). Same answer for 50 seeds, even at 20 trees.
- Status (12 cameras, 41 pairs, `--all-cams`, 224 s cold scan): every camera within 0.57 frames (19.0 ms), RMS 0.28 (plain: 18 frames worst); all 41 pairs kept, 5 at a lower peak, all near the truth. The ascent moves nothing on either run; with 00_02's two good pairs removed it moves 00_02 from -21 to -15.5 (truth -14; was 7.6 frames off without it).
- Next: `associations_at(..., delta = round(s_j - s_i in frames))` per pair, for Steps 5 and 6.


## Planned steps (see `docs/roadmap.md`)
- Step 5: multi-view groups (union-find over the associations at the solved offsets)
- Step 6: bundle adjustment of 3D splines + offsets
