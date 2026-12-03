# Project Notes
*Written by Claude*


## 6 - 2026-12-03: Step 2 B-splines, blank-run cut, script helpers
- Least-squares cubic B-spline per track (not interpolating): clamped uniform knots ≥ `KNOT_SPACING` = 2 frames apart, intervals capped at samples − 3; fitted on undistorted px against local seconds. Tracks under 4 samples dropped, static kept, no extrapolation.
- Stored as power-basis cubics per interval; uniform intervals make lookup a division, so `evaluate_splines` is vectorised and broadcasts ids × times. Matches scipy to 1e-11 px. Fit ~3 s per camera (38 s total), so no cache.
- Held-out test (every 4th sample hidden, moving tracks): median 0.22–0.30 px at spacing 2, 0.25–0.31 at 3, 0.34–0.43 at 4; fit RMS ~0.1 px. Kept 2.
- Tracker: blank runs over `MAX_BRIDGE` = 2 frames end every live track (untrusted bridge); in `TrackSettings`, so caches re-track. Long bridged runs had also made some spline fits singular.
- Check-script helpers moved to `scripts/helpers/` by kind (`run_config`, `analysis`, `reports`, `figures`); scripts keep only run steps. Shared `setup_run` / `track_run`; duplicated figure code merged (`_label_rows`, `_panel_grid`, `_finish`).
- Printed reports stay ASCII (Windows console is cp1252).
- Style pass: shared `spline_rms` (fit and held-out test) and `_no_live_tracks` (tracker start and cut); figure helpers type-hinted.


## 5 - 2026-12-03: Step 1 KLT tracks
- Every track is kept, static ones included (anchors for bundle adjustment, and for matching non-overlapping views on a moving rig). No motion filter; `MIN_TRACK_LENGTH = 2`.
- Blank frames are bridged: the next good frame is tracked from the last good one, and the track keeps its id.
- Shi-Tomasi top-up every 5 good frames, masked around live tracks; forward–backward check at 0.5 px; out-of-image points end.
- Integer `DOWNSCALE`, default 2 (full res took 11 min cold). Positions are always full-res px (pixel-centre aligned). Half res finds fewer corners (~500–1300 live vs ~2000).
- Flat-column `Tracks` per camera (int32/float32; LK is float32 anyway), compressed in `temporal/cache/tracks/<seq>_<cam>.npz`: 10–23 MB each, was 120–140 MB. Reused only if the window, fps and every setting match (the code is not in the key).
- One process per camera, each with its own frame bar and one OpenCV thread: OpenCV's default threads in every worker oversubscribed the CPU (~4× slower). The pool is still limited by the 4-core laptop CPU (~2× over one process).
- Prebuilt LK pyramids are not possible: OpenCV's Python `calcOpticalFlowPyrLK` only accepts images. Pyramids are ~30% of LK time.
- Probe caches merged into `temporal/cache/probes.json` (gitignored); the old `<video>.probe.json` files were deleted.
- Shared run settings moved to `scripts/run_config.py`, so `check_data.py` and `check_tracks.py` always use the same offsets.
- Both check scripts also save their printout to `results/<script>.txt` (`report_to_file`, stdout only, so no tqdm bars).
- Findings: tracks follow people, static dome corners stay as dots; 00_18 has a 28-frame blank run (~1 s) and most tracks survive the bridge.


## 4 - 2026-12-03: Restyle to `style.md`
- Config is Python constants in a CONFIG section at the top of each file (no YAML); `check_data.py` CLI defaults read from it.
- Rule 18 (tagged debug prints) does not apply to this project.
- Behaviour unchanged (same offsets for the same seed, same checks, same figure). Changes: style-guide section headers; named constants with units instead of literal numbers; full-word names; type hints and docstrings everywhere.
- Loops restructured to avoid `continue`, `break` and mid-loop `return` (`load_calibration`, `_draw_start_frame`, `iter_frames`).
- `iter_frames` arguments reordered to `(path, start, skip, n, drop_tail)`, matching `frame_windows`'s `(start, skip, n)`; `draw_offsets` has no defaults (the script's CONFIG is the only source).
- `check_data.py` `main()` split into report steps.


## 3 - 2026-12-03: Faster check script, clearer offset plot
- `probe_video` caches frame counts in `<video>.probe.json` (keyed by file size and mtime): counting is ~5 s per video and the files never change.
- `is_blank` checks every 16th pixel: full-frame `std` cost more than decoding.
- Nested `tqdm` bars in `check_data.py`; `tqdm` added to `requirements.txt`.
- Plot uses one vertical scale (gray levels, with a scale bar) so cameras compare directly; reference marked by colour so labels align.
- Default seed 20250530. Repeat run: 33 s (was ~150 s).


## 2 - 2026-12-03: Findings from the data
- `CAP_PROP_FRAME_COUNT` is wrong for partial files (24220 vs ~1650 real); `POS_MSEC` matches `k/f` exactly.
- Decoded counts differ (1562–1948) because downloads are capped by bytes and bitrates differ; use the minimum.
- Panoptic has blank filler frames (flat gray 79) where the recorder dropped frames. Kept in the sequence, since dropping them would shift the clock; later steps skip them with `is_blank`.
- Frame-difference spikes are mostly encoder keyframes (every 25 frames) plus a few image-wide brightness steps. They sit on file frame numbers, so they carry the injected offset: don't use photometric signals as a timing cue without masking them.


## 1 - 2026-12-03: Step 0 data loader
- Offset convention `local_time = true_time + s`; reference camera `s = 0`; injected by choosing each camera's start frame (`s = −start / fps`).
- Offsets drawn from `N(0, std)`, redrawn beyond `max_offset`, rounded to whole frames (TODO: sub-frame needs interpolation).
- Negative starts are allowed; `frame_windows` raises with the required `start_time` if a window reaches before frame 0.
- Decode sequentially from frame 0 (no seeking); a read-ahead queue drops the last `drop_tail` frames of truncated files.
- Ground-truth poses labelled `pose_source="ground_truth"` so estimated poses can be swapped in later.
- Temporal code is independent of `pipeline/` (own `Camera`, own plot style).
- `check_data.py` checks the loader by plotting per-camera motion on local vs corrected time; corrected traces line up.
