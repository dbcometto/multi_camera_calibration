# Project Notes
*Written by Claude*


## 8 - 2026-12-03: Step 3 tuning sweep and geometry-only ceiling
- Transfer check off by default (`TRANSFER_TOLERANCE` None, code kept); `check_associations.py` reports the default only, with a two-panel matches figure (random sample, most votes).
- New levers: `CONTRAST_THRESHOLD`, `CLAHE_CLIP` (descriptors only), `ratio` and `max_time_gap` on `associate_cameras`; `cache_dir` keeps sweep descriptors out of the full-window cache.
- `tune_associations.py`: 6 cameras (14 pairs within 90 deg), first 10 s, one lever at a time; 257 s cold.
- Ceiling: a geometry-only oracle (every moving track of i against every track of j at the injected offset, < 4 px for >= 4 frames), judged like the runs. Mean recall 68%, 58% counting only j's moving tracks; 3-7 consistent candidates per moving track (p90 7-15), so mildly inflated, not dominated by accidental passes.
- Baseline recall 3.9% (3.8% moving-only), 85.7k candidates, 2.3% consistent. Best single lever: attach radius 3, 6.4% at 2.3x candidates. Contrast 0.02/0.01 add keypoints but no recall; CLAHE +0.4 pt; ratio 0.8 -42% candidates for -0.8 pt; time gap 1 s loses recall (true pair offsets reach 1.17 s), 2 s = default.
- Conclusion: appearance tuning cannot close the gap to the ceiling; the loss is after description (cross-view matching or transfer), likely SIFT on non-rigid people at 20-90 deg. Phase 2 (combined runs) not done.
- Decision: rework association as geometry-led and merge it with Step 4 (offset scan over all moving-track pairs, appearance optional as a weight). Planned with another agent.
- Caveats: tuned on one sequence; one lever at a time misses interactions; the oracle count is at the true offset only, so accidental passes at wrong offsets are not yet measured.


## 7 - 2026-12-03: Step 3 appearance-only track association
- Step 3 is appearance only: many-to-many candidate track pairs per camera pair, tuned for recall. Geometry and time (offset vote, inliers, one-to-one, sub-frame) all move to Step 4, so the epipolar-vs-offset objective lives in one place.
- Descriptors are real SIFT keypoints attached to nearby tracks (within 1 keypoint size), with the track's offset stored in the keypoint's frame; a keypoint match carries it across to pick the track (Lowe-style similarity). Fixed-size upright descriptors were ruled out: roll differs up to ~33 deg and scale up to ~1.5x between HD cameras. OpenCV's angle sign checked on a rotated frame.
- Per-track triggers (first sample, moved 20 px, or 30 frames since the last descriptor), served on a 5-frame SIFT grid. Matching limited to `2 * max_offset + gap` of local time; ratio test against the runner-up from the best match's own frame (repeat descriptors of one point are not rivals).
- Camera pairs capped at 90 deg (41 of 66; median pair angle is 66 deg).
- SIFT on frames shrunk 2x: 4x cheaper (OpenCV upsamples 2x first), 4% fewer tracks with a correct candidate. Cold description 285 s for 12 cameras (was ~25 min at full res); association 12 s.
- Bug found while profiling: attachments must be sorted by keypoint (association looks them up with `searchsorted`); unsorted, keypoint matches mapped to the wrong tracks.
- Results vs truth (consistent = median epipolar distance < 4 px at the injected offset; correct static matches sit at 1.9 px, calibration noise): recall 0.4-12.8% with the transfer check, 1.2-19.6% without, falling with pair angle; consistent share 1-8%, rising with votes. The check cuts candidates ~2.7x for ~35% less recall. Keypoint matches themselves are only 8-25% consistent: cross-view SIFT on this scene is weak.
- Tracker helpers made public for reuse: `init_worker`, `shrink_frame`, `to_full_res`.


## 6 - 2026-12-03: Step 2 B-splines, blank-run cut, script helpers
- Least-squares cubic B-spline per track (not interpolating): clamped uniform knots >= `KNOT_SPACING` = 2 frames apart, intervals capped at samples - 3; fitted on undistorted px against local seconds. Tracks under 4 samples dropped, static kept, no extrapolation.
- Stored as power-basis cubics per interval; uniform intervals make lookup a division, so `evaluate_splines` is vectorised and broadcasts ids x times. Matches scipy to 1e-11 px. Fit ~3 s per camera (38 s total), so no cache.
- Held-out test (every 4th sample hidden, moving tracks): median 0.22-0.30 px at spacing 2, 0.25-0.31 at 3, 0.34-0.43 at 4; fit RMS ~0.1 px. Kept 2.
- Tracker: blank runs over `MAX_BRIDGE` = 2 frames end every live track (untrusted bridge); in `TrackSettings`, so caches re-track. Long bridged runs had also made some spline fits singular.
- Check-script helpers moved to `scripts/helpers/` by kind (`run_config`, `analysis`, `reports`, `figures`); scripts keep only run steps. Shared `setup_run` / `track_run`; duplicated figure code merged (`_label_rows`, `_panel_grid`, `_finish`).
- Printed reports stay ASCII (Windows console is cp1252).
- Style pass: shared `spline_rms` (fit and held-out test) and `_no_live_tracks` (tracker start and cut); figure helpers type-hinted.


## 5 - 2026-12-03: Step 1 KLT tracks
- Every track is kept, static ones included (anchors for bundle adjustment, and for matching non-overlapping views on a moving rig). No motion filter; `MIN_TRACK_LENGTH = 2`.
- Blank frames are bridged: the next good frame is tracked from the last good one, and the track keeps its id.
- Shi-Tomasi top-up every 5 good frames, masked around live tracks; forward-backward check at 0.5 px; out-of-image points end.
- Integer `DOWNSCALE`, default 2 (full res took 11 min cold). Positions are always full-res px (pixel-centre aligned). Half res finds fewer corners (~500-1300 live vs ~2000).
- Flat-column `Tracks` per camera (int32/float32; LK is float32 anyway), compressed in `temporal/cache/tracks/<seq>_<cam>.npz`: 10-23 MB each, was 120-140 MB. Reused only if the window, fps and every setting match (the code is not in the key).
- One process per camera, each with its own frame bar and one OpenCV thread: OpenCV's default threads in every worker oversubscribed the CPU (~4x slower). The pool is still limited by the 4-core laptop CPU (~2x over one process).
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
- Decoded counts differ (1562-1948) because downloads are capped by bytes and bitrates differ; use the minimum.
- Panoptic has blank filler frames (flat gray 79) where the recorder dropped frames. Kept in the sequence, since dropping them would shift the clock; later steps skip them with `is_blank`.
- Frame-difference spikes are mostly encoder keyframes (every 25 frames) plus a few image-wide brightness steps. They sit on file frame numbers, so they carry the injected offset: don't use photometric signals as a timing cue without masking them.


## 1 - 2026-12-03: Step 0 data loader
- Offset convention `local_time = true_time + s`; reference camera `s = 0`; injected by choosing each camera's start frame (`s = -start / fps`).
- Offsets drawn from `N(0, std)`, redrawn beyond `max_offset`, rounded to whole frames (TODO: sub-frame needs interpolation).
- Negative starts are allowed; `frame_windows` raises with the required `start_time` if a window reaches before frame 0.
- Decode sequentially from frame 0 (no seeking); a read-ahead queue drops the last `drop_tail` frames of truncated files.
- Ground-truth poses labelled `pose_source="ground_truth"` so estimated poses can be swapped in later.
- Temporal code is independent of `pipeline/` (own `Camera`, own plot style).
- `check_data.py` checks the loader by plotting per-camera motion on local vs corrected time; corrected traces line up.
