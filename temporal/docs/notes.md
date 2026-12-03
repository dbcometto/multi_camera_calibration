# Project Notes
*Written by Claude*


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
