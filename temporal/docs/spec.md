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
    step1_tracks/tracker.py  KLT tracks per camera (OnlineTracker: one frame at a time)
    step2_splines/splines.py least-squares cubic B-spline per track, vectorised evaluation
    step3_association/
      geometry.py            camera pairs, F, epipolar distances, moving tracks
      association.py         per camera pair: offset scan (votes, candidate peaks); associations at any offset
    step4_offsets/offsets.py camera offsets from the pair curves: RANSAC over spanning trees, coordinate ascent, weighted refit
    step5_replay/replay.py   Steps 1-4 online: frame-by-frame tracking, a chunk scanned every second, votes summed, solved
    plots.py                 figure style (independent of pipeline/)
  scripts/
    run_batch.py             Steps 0-4 on the whole window: tracks + pair scans + motion signal (checkpoints only)
    plot_batch.py            solve (0.2 s) -> camera / pair reports + six figures
    run_replay.py            Step 5: replay with a live window, estimates saved after each one
    plot_replay.py           estimate table + last-estimate reports + six figures
    run_replay_stats.py      Step 5 repeated: N_RUNS replays, one offset draw (seed) each, no window
    plot_replay_stats.py     per-run accuracy / compute table + statistics across runs + two figures
    checks/                  one check + plot pair per substep: data, tracks, splines, associations
    helpers/
      checkpoints.py           npz checkpoint files keyed by their stored config
      run_config.py            shared run settings, setup_run, the cached stages, report_to_file
      analysis.py              computations (motion signal, track summaries, held-out test, peak checks, triangles, replay history)
      reports.py               printouts
      figures.py               figures and their constants, the live replay window
  cache/                     gitignored: <stage>/<name>_<config hash>.npz (probes, tracks, scans, motion, splines, replay)
  results/<script>/          each plot script's report.txt and figures
  docs/                      spec, design (choices + flowgraph), results (plain-language overview), notes, roadmap, style, process
```


## Scripts and checkpoints
- The pipeline holds no caches and takes no settings objects: every setting is an ALL_CAPS constant in its module's CONFIG.
- No script takes command-line arguments. `run_config.py` holds what every script shares (`CAMS`, `OFFSET_STD`, `SEED`, `MAX_OFFSET`, `WINDOW_START`, `TRACK_DURATION`). Each run or check script sets its own cameras and durations in its CONFIG, and its plot script imports them:
  - `run_batch`: `SOLVED_CAMS` (6) and `SCAN_DURATION` (10 s);
  - `run_replay`: `SOLVED_CAMS` and `REPLAY_DURATION` (20 s);
  - `run_replay_stats`: `N_RUNS` (5) and `STATS_DURATION` (10 s), seeds `SEED + run`, cameras from `run_replay`;
  - `check_associations`: `SCAN_CAMS` and `SCAN_DURATION`;
  - `check_data`: `DATA_DURATION` (10 s).
  Camera lists must hold the reference `00_00` (`in_camera_order` checks); `CAMS` solves all 12.
- Run and check scripts compute and save checkpoints, printing only progress. Plot scripts load them (`compute_missing=False`, raising if one is missing), then write `results/<name>/report.txt` and the figures.
- Checkpoint = `cache/<stage>/<name>_<hash>.npz`: the arrays plus `_config`, which is `config_of(modules..., extras)`: every JSON-able ALL_CAPS constant of the modules it depends on except folders (`*_DIR`), plus the windows, frames and cameras. It is reused only when the stored config matches. Code changes are not in the key.
- Cached stages (`run_config.py`): `cached_probes` (per video, with file size and time), `cached_tracks` (per camera; missing ones tracked together in the process pool), `cached_scans` (per pair and grid variant), `cached_motion`, `cached_splines`, `save_replay_history` / `load_replay_history`.
- Scripts sharing cameras and durations share checkpoints: `run_batch` and `check_associations` reuse the same scans, and every script reuses the same tracks.


## Step 0: Data (`loader.py`)
| Function | Returns / does |
|---|---|
| `load_calibration(seq, cams)` | `{cam: Camera(K, dist, R, t, pose_source="ground_truth")}` |
| `undistort_points(xy, cam)` | undistorted pixels (`P=K`); points only, never whole frames |
| `probe_video(path, progress)` | `VideoInfo(fps, width, height, n_decoded, pos_msec)`; counts by decoding (~5 s; cached by the scripts) |
| `check_videos(infos)` | raises on fps/size/timestamp mismatch, warns on count spread; returns `n_common = min(n) - drop_tail` |
| `draw_offsets(cams, fps, std, seed, max_offset)` | the injected-offsets dict: Gaussian, `\|s\| <= max_offset`, whole frames |
| `injection_from_frames(start_frame, fps)` | the same dict from hand-picked start frames |
| `frame_windows(injected, n_common, start_time, duration)` | `{cam: dict(start, skip, n)}` for `iter_frames` |
| `iter_frames(path, start, skip, n, drop_tail)` | yields `(k, t = k/fps, gray)`; sequential decode, no seeking |
| `is_blank(gray)` | True for Panoptic filler frames (flat gray) |

Offset injection: camera c's local frame 0 is file frame `start_c`, so local frame k is file frame `start_c + k` and `s_c = -start_c / fps`.


## Step 1: Tracks (`tracker.py`)
| Function / class | Returns / does |
|---|---|
| `Tracks` | one camera, flat columns sorted by `(track_id, k)`: `track_id, k, xy, xy_undistorted, blank_k, n_rejected`; `times`, `track_rows()` |
| `OnlineTracker(camera, fps, keep_frames)` | the tracking loop, one frame at a time: `add_frame(k, gray)`: LK forward + backward, top-up detection, short blank runs bridged, long ones cut; `recent_tracks()`: the last `keep_frames` frames (None = all) as a `Tracks` |
| `track_camera(path, camera, window, fps)` | one pass over the window: an `OnlineTracker` fed by `iter_frames` |
| `track_cameras(paths, cameras, windows, fps)` | `{cam: Tracks}`, one process per camera, one OpenCV thread each |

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
| `fit_cameras(tracks, knot_spacing, min_samples)` | `{cam: Splines}` (~3 s per camera) |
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
| `scan_frames(window, max_offset, fps, n_frames)` | i's frames to scan: `offset_reach` inside the window, so j has frames at every tested offset |
| `scan_pair(tracks_i, tracks_j, fundamental, frames, max_offset, grid_step, speed_allowance, offsets)` | `PairOffset(offsets, votes, n_moving_i, n_moving_j)`; properties `peak_frames`, `peak` (s), `normalized_votes` (votes / mean), `strength` (its max). The two settings the grid test varies are arguments (defaults = CONFIG); `offsets` = the grid points to test (None = all; the replay narrows them) |
| `PairOffset.candidate_peaks(exclusion)` | `(offsets, strengths)`: local maxima, strongest first, none within `PEAK_EXCLUSION` (3) frames of a stronger one; rank 0 = `peak_frames` |
| `associations_at(tracks_i, tracks_j, fundamental, frames, max_offset, delta)` | `PairAssociations(delta, track_i, track_j, passes, overlap)`: pairs consistent at one offset (~0.3 s) |

- Grid: multiples of `GRID_STEP` (1 frame) within `offset_reach` = `PAIR_OFFSET_SPAN * max_offset` (60 frames: 121 offsets); moving tracks only, on both sides; every `FRAME_STRIDE`-th (2) frame of i.
- Pass: symmetric epipolar distance under `EPIPOLAR_TOLERANCE` (4 px) + j's speed x `GRID_STEP` / 2 (`SPEED_ALLOWANCE`). Consistent at delta: passes at >= `MIN_OVERLAP` (10) frames and at half the frames both tracks span.
- `EPIPOLAR_BANDS` (True; False = a full distance table per frame): every line in j passes through j's epipole (`geometry.epipole`), so only j's points within an angle band around each line are measured, every evaluated frame of one offset at once. Exact: a pass has `d_j < 2 tol / (1 + normal_ratio)`, which bounds the band (+ `BAND_MARGIN` 1 px); votes identical on 6 test pairs. Not faster yet (note #17).
- Votes: each moving track of i spreads one vote over the offsets where it has a consistent partner. Peak = rough pair offset; strength = peak / mean votes.
- Track samples are compared directly (whole frames); splines are not used yet.
- Check (`checks/check_associations.py`, `SCAN_CAMS` (6 cameras, 14 pairs) over `SCAN_DURATION` (10 s), ~2 min cold; reported by `plot_associations.py`): peak vs truth, strength, runner-up (second candidate peak), moving tracks, associations at the peak; grid mismatch test (odd true offsets on an even grid); vote-curve figure (normalized votes, 6-column grid on one shared scale, the same layout as Step 4's).
- Status: 9/14 pairs exact, 12/14 within 1 frame. Camera 00_02's pairs are weak and can be wrong (00_02-00_13 peaks at +60 vs +27). At 12 cameras (41 pairs): 24 exact, 36 within 1 frame; the 5 wrong peaks (+7 to +57 frames off) all involve 00_13 or 00_21 as j, 4 of them at the +60 grid edge.


## Step 4: Camera offsets (`offsets.py`)
From `{(cam_i, cam_j): PairOffset}` (Step 3's curves, `delta_ij = s_j - s_i` in frames), one offset per camera, `s = 0` for the first.

| Function / class | Returns / does |
|---|---|
| `fit_offsets(cams, deltas, weights)` | weighted least squares on the incidence matrix -> `{cam: frames}`; NaN for cameras the pairs do not join to the reference |
| `curve_score(result, delta)`, `score_offsets(results, offsets)` | normalized votes at an offset or array of offsets (interpolated, 0 off the grid); their sum over pairs at a set of offsets |
| `camera_scores(results, offsets, cam, trial_offsets)` | summed curve score of cam's pairs with cam at each trial offset, the others held (the ascent's step; the score-slice figure) |
| `solve_offsets(results, cams)` | `OffsetSolution(cams, fps, offsets_frames, pairs {pair: PairFit}, ransac_offsets, ransac_score, score)`; `offsets` (s); uses `N_HYPOTHESES` (500), `RANSAC_SEED`, `AGREEMENT_TOLERANCE` (2 frames) |
| `PairFit` | `peak` (used), `rank` (0 = top, `REJECTED` = -1), `strength` (its weight), `curve_score`, `residual` (frames); `kept` |

- RANSAC: random spanning trees of the pairs' top peaks (Kruskal on shuffled pairs), each solved exactly; score = `score_offsets` over every pair's whole curve, so a pair whose true peak was narrowly beaten still adds almost its full strength.
- Coordinate ascent from the best tree, same score: each camera after the reference moves to its best offset on the pair grid (+/-60 frames), the others held, until a pass moves none. Trees use top peaks only, so they never place a camera whose every top peak is wrong; the ascent does.
- Refit: each pair's candidate peak nearest the ascent's offsets, if within `AGREEMENT_TOLERANCE`, else rejected; weighted least squares on those, weights = each peak's strength. Instant (0.2 s for 14 pairs).
- Run (`run_batch.py`, `SOLVED_CAMS` over `SCAN_DURATION`) and report (`plot_batch.py`): per camera true / plain least squares / solved; per pair used peak, rank, curve score, residual, near truth, top-peak triangle closures (diagnostic); score before and after the ascent.
- Figures (`results/batch/`): `curves` (every pair's normalized votes centred on the solution, shared scale), `scores` (score slice per camera), `errors` (solved vs plain per camera, zoomed in ms), `matrix` (camera x camera: Step 3 top-peak error above the diagonal, Step 4 status and residual below), `timeline` (scanned window in true time, true vs estimated), `motion` (the motion traces on each camera's own clock, then corrected by the injected offset (camera-coloured dashes) and by the estimate (gray dashes in their gaps) in one column).
- Status (6 cameras): every camera within 0.59 frames (19.6 ms), RMS 0.37 frames (plain least squares: 7.3 frames worst); all 14 pairs kept, 00_02-00_13 and 00_02-00_21 at their 2nd and 3rd peaks (+28, +44; truth +27, +43). Same answer for 50 seeds, even at 20 trees.
- Status (12 cameras, 41 pairs, `SOLVED_CAMS = CAMS`, 224 s cold scan): every camera within 0.57 frames (19.0 ms), RMS 0.28 (plain: 18 frames worst); all 41 pairs kept, 5 at a lower peak, all near the truth. The ascent moves nothing on either run; with 00_02's two good pairs removed it moves 00_02 from -21 to -15.5 (truth -14; was 7.6 frames off without it).
- Next: `associations_at(..., delta = round(s_j - s_i in frames))` per pair, for Steps 6 and 7.


## Step 5: Online replay (`replay.py`, `OnlineTracker` in `tracker.py`)
The videos are played back frame by frame, and every `UPDATE_INTERVAL` (1 s) the offsets are estimated from only the frames seen so far. Standalone: no track or scan checkpoints (it stands in for a live run); only the motion signal over the scanned frames is cached first, for the report's motion figure.

| Function / class | Returns / does |
|---|---|
| `chunk_frames(window, max_offset, fps)` | `scan_frames` split into whole chunks of `UPDATE_INTERVAL` |
| `add_votes(total, chunk)` | a pair's running `PairOffset` with one chunk's votes added (a narrowed chunk at its offsets only) |
| `is_settled(solutions)`, `narrowed_offsets(grid, solution, cam_i, cam_j)` | the lock test; a pair's grid points within `NARROW_REACH` of its predicted offset |
| `iter_camera_frames(paths, windows)` | `(k, {cam: gray})`, every camera's frame k together |
| `replay_offsets(cameras, paths, windows, fps, max_offset)` | an `OnlineTracker` per camera in `paths`; yields `ReplayEstimate(time, chunk, n_chunks, results, solution)` after each chunk |

- A chunk is scanned once every camera has frames up to its end + `offset_reach` (2 s), so the first estimate comes at 5 s (window start + 2 s margin + 1 s chunk + 2 s). Each tracker keeps chunk + 2 x reach = 150 frames.
- Each update tracks 1 s, scans one chunk and solves on 121-point curves, so its cost does not grow with elapsed time.
- "Moving" (10 px) is judged within the chunk (i) or chunk +/- 2 s (j), not over a 10 s scan.
- Narrowing (`NARROW_SCAN`, True): once `LOCK_ESTIMATES` (3) estimates in a row move no camera by more than `LOCK_TOLERANCE` (1 frame), each later chunk scans a pair only within `NARROW_REACH` (5) frames of `round(s_j - s_i)` from the latest estimate (11 of 121 offsets), re-centred every chunk; it stays locked. `ReplayEstimate.narrowed` / the report's scan column show where. Caveat: a track then spreads its vote over fewer offsets, so locked chunks weigh more near the estimate, and a biased estimate can reinforce itself.
- Run (`run_replay.py`, `SOLVED_CAMS` over `REPLAY_DURATION`, 20 s = 15 estimates, the window being 599 frames): a live window redrawn per estimate (`LiveReplayFigure`); the `ReplayHistory` (`analysis.py`: times, offsets per estimate, pairs kept, compute, the summed votes) saved to `cache/replay/` after each estimate, so a stopped run keeps its estimates.
- Report (`plot_replay.py`, `results/replay/`): one row per estimate (time, compute, scan all / narrow, each camera's error, worst, RMS, pairs kept), then Step 4's reports on the last estimate's summed votes; figures `convergence` (error vs time, full and zoomed to +/-3 frames), then Step 4's `curves`, `scores`, `errors`, `timeline` (the chunks scanned up to the last estimate) and `motion`. `scanned_frames` (`run_replay.py`) gives the scanned frames to both scripts.
- Repeated runs (`run_replay_stats.py`, `plot_replay_stats.py`, `results/replay_stats/`): `N_RUNS` replays over `STATS_DURATION`, each with its own seed (`setup_run(duration, seed)`), through the same loop as `run_replay` (`replay_and_save` in `run_config.py`); a complete saved run is skipped. Report: per run the last estimate's worst / RMS error, settle time (every error within `SETTLE_TOLERANCE`, 1 frame, from then on), lock time, pairs kept, compute (first estimate, mean / max of the later ones, total, x real time), then mean / std / min / max over the runs (`replay_summary`, `report_replay_runs`); figures `errors` (worst error per run, log scale) and `compute` (compute per estimate per run, against real time).
- Status (20 s, 6 cameras, both toggles on): locked at 13 s; at 19 s every camera within 0.64 frames (21.5 ms), RMS 0.46 (batch at 10 s: 0.59, 0.37), all 14 pairs kept at their top peaks. Compute per estimate: 6-20 s before the lock (grows with scene motion), 7.0-8.5 s after (~7.5x slower than real time); the first estimate takes ~25 s (5 s tracked).


## Planned steps (see `docs/roadmap.md`)
- Step 6: multi-view groups (union-find over the associations at the solved offsets)
- Step 7: bundle adjustment of 3D splines + offsets
