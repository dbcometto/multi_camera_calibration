# Plan: Step 5, online replay of the timing pipeline

## Context
The batch pipeline estimates the offsets once, after tracking a whole window and scanning it. The goal here is an
**online replay**: the recorded videos are played frame by frame, every camera is tracked as its frames arrive,
and once a second the pipeline gives the best offset estimate *at that moment*, using only the frames seen so far.
It is standalone (no batch track or scan caches), runs from one script, and links Steps 0-4 end to end.
Real-time compute is not a goal, but each update should cost the same (semi-realtime): 1 s of new video means
1 s of new work, not a rescan of everything so far.

Decisions settled with the user:
- **Additions only.** Nothing in the batch pipeline changes behaviour; new classes, functions and files only.
- **Naming.** `timing_pipeline/step5_replay/replay.py` and `scripts/check_replay.py`. In the docs, the planned
  multi-view groups become Step 6 and bundle adjustment becomes Step 7.
- **Chunked votes.** Every 1 s, the newest chunk of frames is scanned once with the existing `scan_pair`, and its
  vote curve is added to a running sum per pair. `solve_offsets` then runs on the sums.
- **Standalone, run from a script.** Frames are decoded and tracked live; no track or association caches.


## How it works (what the module docstring will say)
1. Every camera's frames are read together, local frame k at a time (`iter_frames` per camera, zipped).
2. Each camera has an `OnlineTracker`: the same KLT steps as `track_camera`, applied to one frame at a time. It
   keeps only the last few seconds of observations.
3. Camera i's frames are cut into 1 s chunks (`scan_frames`, split). A chunk is scanned once camera j has frames
   up to its end plus the largest tested offset (2 s). So an estimate at time T uses only frames before T, and
   arrives 2 s after its chunk ends.
4. Each pair's chunk vote curve is added to that pair's running total (`PairOffset` with summed votes).
5. `solve_offsets` on the totals gives the estimate at time T; it is yielded right away.

## Files

### Add to `timing_pipeline/step1_tracks/tracker.py`: `OnlineTracker` (new class only)
- `OnlineTracker(camera, fps, settings, keep_frames)`; `add_frame(k, gray)`; `recent_tracks() -> Tracks`.
- `add_frame` has the same flow as the body of `track_camera`'s loop: blank bridging and cutting, `_track_step`,
  `_detect` top-ups. It reuses the module's helpers (`_track_step`, `_detect`, `_no_live_tracks`, `shrink_frame`,
  `to_full_res`, `undistort_points`), so it lives in the same module as them.
- Observations are kept per frame in a deque of `keep_frames` frames, undistorted as they arrive.
  `recent_tracks()` builds a normal `Tracks` from them (sorted by `(track_id, k)`, `_keep_long_tracks` applied),
  so `scan_pair` takes it unchanged.
- NOTE/TODO in code: this is the same loop body as `track_camera`. `track_camera` could loop over
  `OnlineTracker`, but it is left untouched to keep the batch path as is. This duplicated flow is the one cost of
  the additions-only rule.

### New `timing_pipeline/step5_replay/__init__.py` (empty) and `replay.py`
- CONFIG: `UPDATE_INTERVAL = 1.0` (s of camera i's frames per chunk, so also the time between estimates).
- `ReplayEstimate` dataclass: `time` (s since the window start, when the estimate is available), `chunk` (range of
  i's frames just added), `results` (`{pair: PairOffset}` running totals), `solution` (`OffsetSolution`).
- `chunk_frames(window, max_offset, fps, settings, interval) -> list[range]`: `scan_frames(...)` split into whole
  chunks.
- `add_votes(total, chunk) -> PairOffset`: votes summed. NOTE: `n_moving` sums count a track once per chunk.
- `iter_camera_frames(paths, windows) -> Iterator[(k, {cam: gray})]`: zip of `iter_frames`; every window shares
  `skip` and `n`, so the k's line up.
- `replay_offsets(cameras, paths, windows, fps, max_offset, track_settings, association_settings,
  offset_settings, max_pair_angle, interval) -> Iterator[ReplayEstimate]`: the flow above. It reuses
  `camera_pairs`, `fundamental_matrix` (once per pair), `offset_reach`, `scan_pair`, `solve_offsets`. The tracker
  buffer is `interval + 2 * reach` frames, enough for any chunk scan. tqdm over frames.
- No cache: a replay stands in for a live run. NOTE for style rule 19.

### New `scripts/check_replay.py` (same shape as `check_offsets.py`)
- Arguments: `add_run_arguments` + `--duration` (CONFIG `REPLAY_DURATION = 20.0` s of video, i.e. 16 estimates
  from 5 s on), `--interval`, `--downscale`, `--all-cams`.
- Steps:
  1. `setup_run` (Step 0: calibration, probe, injected offsets, windows).
  2. `replay_offsets` over `SCAN_CAMS`, or every camera with `--all-cams`, at `SCAN_FRAME_STRIDE`, printing one line
     per estimate as it arrives.
  3. A final report.
  4. Figures.
- Output to `results/check_replay[_all_cams].txt` via `report_to_file`.

### Additions to the script helpers
- `analysis.py`: `plain_offsets(results, cams)`, the least-squares baseline on top peaks, the same as
  `check_offsets`' inline lines (left untouched there).
- `reports.py`: `report_replay_update(estimate, injected)`, one line per update: time, chunk count, each camera's
  error (frames), worst, RMS, pairs kept.
- `figures.py`: `plot_replay(estimates, injected, path)`, each camera's error (frames) against elapsed time, one
  line per camera, with a +/- half-frame band (reusing `CAMERA_COLORMAP`, `HALF_FRAME_ALPHA`, `true_offsets_frames`).
- Reused as is at the end: `report_camera_offsets`, `report_pair_fits`, `triangle_closures`,
  `plot_offset_curves` (the summed curves -> `check_replay_curves.png`), `plot_offset_errors`.

### Docs
- `spec.md`: layout lines (`step5_replay/replay.py`, `check_replay.py`), a short Step 5 section, and planned steps
  renumbered to 6-7.
- `roadmap.md`: Step 5 replay added to the build order and later steps renumbered. Open items:
  - narrow the offset grid after lock-on (the real-time lever);
  - running counts instead of chunks, if chunk evidence proves too weak;
  - the `OnlineTracker` / `track_camera` duplication.
- `notes.md`: one new note (decisions: chunked votes, additions only, standalone).

## Expected cost (4-core laptop, not real time; rough, from measured batch timings)
- **Tracking.** The batch run tracked 12 cameras x 52 s in ~5.5 min using a process pool that gives ~2x, so about
  1 s of compute per camera per second of video in one process. The replay tracks every camera in one process,
  frame by frame, so ~6 s per video second for 6 cameras and ~12 s for 12.
- **Scanning.** The batch scan of 10 s at stride 2 took ~2 min for 14 pairs and 224 s for 41 pairs, so ~12 s and
  ~22 s per second of i's frames.
- **Solving.** `solve_offsets` takes ~0.2 s per update.
- **Total for the default 20 s replay.** It tracks 20 s and scans 16 chunks (the first and last 2 s are margin):
  - `SCAN_CAMS`: 20 x 6 + 16 x 12 = ~5.5 min.
  - `--all-cams`: 20 x 12 + 16 x 22 = ~10 min.
- **Why every update costs the same.** Each update tracks 1 s of new frames, scans one 1 s chunk (`scan_pair` cuts
  the tracks to the chunk +/- 2 s, so its cost depends on the chunk length, not the elapsed time), rebuilds tracks
  from a fixed 5 s buffer, and solves on fixed 121-point curves. Nothing grows with elapsed time. It still varies
  with scene activity (more moving points cost more).
- **What drives the cost** (from the code and settings, not profiled):
  - **Tracking.** For each camera and frame: a 1080p H.264 decode, plus LK run twice (forward and backward) on
    ~500-1300 live points. Pyramids are rebuilt on each call. Every 5 frames there is also a detection step, which
    draws a Python-loop mask of one circle per live point and calls `goodFeaturesToTrack`.
  - **Scanning.** Per pair, every evaluated frame of i is tested against 121 frames of j, one per offset. At stride
    2 that is ~1800 all-against-all epipolar tables per second of video, each about (moving points of i) x
    (moving points of j), a few hundred each. The 121 offsets are the big factor; narrowing the grid after lock-on
    is the main speed-up (roadmap item).
- **Caveat.** "Moving" (10 px) is judged within a chunk's 1 s (+/- 2 s for j), so fewer tracks qualify than in a
  10 s scan. Chunk scans may be cheaper than this, with fewer votes.

## Verification
- I check imports and diagnostics, then run a short smoke run (`--duration 7`, two estimates, about 1 min) to catch
  errors. The same run under `cProfile` gives the real split between decoding, LK, detection and the epipolar tables.
- You run the full `python temporal/scripts/check_replay.py` (and `--all-cams`) to watch the bars.
- What to look for:
  - Estimates start at about 5 s and tighten over time.
  - The final errors are compared with the batch `results/check_offsets.txt` (every camera within 0.59 frames, RMS
    0.37); chunk scans are noisier, so the replay may need more seconds to match.
  - The convergence figure shows when each camera settles.
- The batch scripts are not modified, so `check_offsets.py` gives the same results as before.
