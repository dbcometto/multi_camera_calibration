# Project Notes
*Written by Claude*


## 20 - 2026-12-08: Repeated replay runs for statistics
- Decisions (interviewed): 5 runs over 10 s of the same video, each with a new offset draw (seed `SEED + run`); run_replay's 6 cameras; no live window; report + 2 figures.
- `run_replay_stats.py` / `plot_replay_stats.py`. The replay loop moved to `run_config.replay_and_save` (used by both run scripts); `setup_run` takes a seed; `saved_replay_history` lets a stopped batch skip complete runs (the checkpoint key already holds the windows, which differ per seed).
- Per run (`replay_summary`): final worst / RMS error, settle time (all within 1 frame from then on), lock time, pairs kept, compute (first, mean / max later, total, x real time); mean / std / min / max over runs.
- 10 s gives 6 estimates (5-10 s), so the lock (3 settled estimates) can narrow at most the last chunks.


## 19 - 2026-12-08: Batch figures on the replay
- `plot_replay` also draws `scores`, `timeline` and `motion` on the last estimate, as `plot_batch` does.
- The motion signal needs decoding, so `run_replay` caches it over the scanned frames before the replay starts (~5 s per camera), keeping plot scripts load-only; a stopped run still has it. `scanned_frames(setup, n_chunks)` is the one source of those frames; the timeline uses the chunks up to the last estimate.
- Motion figure with an estimate: the two corrected columns merged into one, injected in camera-coloured dashes, the estimate in gray dashes shifted into their gaps (placed with the reference's injected offset), so a right estimate reads as one two-tone line.
- Solved = plain on the replay: every pair's top peak is kept, so the weighted refit and the plain fit are the same fit (the errors figure draws solved as a ring so the x shows).


## 18 - 2026-12-08: Figure cleanup
- Every plot is its own gray box (no spines, white grid lines), with constrained layout so boxes never touch; stacked-row figures (motion, live tracks) get one gray band per camera row.
- Titles are short descriptions (no step numbers or notes); the gray footnote paragraphs are gone, replaced by a one-row symbol legend under the plots (`_finish(..., legend)`).
- Colours: the dataviz skill's reference palette (`plots.py`); cameras take its 8 slots in order, then repeat dashed (`camera_style`), replacing tab20. The timeline draws the truth gray and the estimate blue.
- `plot_vote_curves` no longer takes the cameras (the viewing angle and strength left the panel titles).


## 17 - 2026-12-08: Faster scan: epipolar bands and a narrowed replay grid (both toggleable)
- Epipolar bands (`EPIPOLAR_BANDS`, Step 3): every line in j passes through j's epipole, so only j's points in an angle band around each line are measured; the band is bounded exactly (`d_j < 2 tol / (1 + normal_ratio)` + 1 px margin). All evaluated frames of one offset run in one batch (one call per offset, not per frame pair). The full table stays as the False branch.
- Result (6 pairs, 5 s scan): votes identical, but 0.9-1.2x the speed. Measured on 00_00-00_24 at one offset: 5.8 M table pairs, 215 k candidates (3.7%), 90 k passes (1.5%). The full table costs ~7 ns per pair (one matrix product); the band ~200 ns per candidate (gathers, lines rebuilt per candidate). Passes are dense (~3.5 per point per frame: moving points crowd on people, and the far epipole squeezes j's points into a ~0.2 rad fan), so the floor is ~1.5% of the table.
- My earlier estimate (bands ~10x) was wrong: the per-frame cost was arithmetic, not call overhead.
- Narrowed grid (`NARROW_SCAN`, Step 5): locked once 3 estimates in a row move no camera by more than 1 frame; then each pair scans +/-5 frames around its predicted offset (11 of 121), re-centred per chunk, never re-widened. `scan_pair(offsets=)`, `add_votes` by index, `narrowed` in the history and report.
- Full replay (20 s, 6 cameras, both on): locked at 13 s; at 19 s within 0.64 frames, RMS 0.46 (batch 10 s: 0.59, 0.37); 14 of 14 pairs at their top peaks. Compute per estimate 6-20 s before the lock, 7.0-8.5 s after. No drift while locked.


## 16 - 2026-12-08: Restructure for readability
- Why: each stage had 4-5 wrapper layers (run, cache, all cameras, run_config, script), and each setting was written three times (constant, settings dataclass, cache key).
- Decisions (interviewed):
  - plain CONFIG constants: `TrackSettings`, `AssociationSettings` and `OffsetSettings` removed;
  - no caches in the pipeline; npz checkpoints in the scripts only (`helpers/checkpoints.py`);
  - each checkpoint stores the config it was made from (`config_of`: every ALL_CAPS constant of the modules it depends on, plus windows, frames and cameras), so no setting is listed twice;
  - no CLI arguments;
  - each run or check script sets its own cameras and durations, and its plot script imports them (`ALL_CAMS`, `SCAN_CAMS` and the durations left `run_config`);
  - compute / plot split: `run_batch` + `plot_batch` (was `check_offsets`), `run_replay` + `plot_replay` (was `check_replay`); substep pairs in `scripts/checks/`;
  - results go to `results/<name>/`; the old flat results were moved to `results/past/`;
  - splines stay in the pipeline; the live window stays in `run_replay`.
- `track_camera` now loops over `OnlineTracker.add_frame`, so the loop body is written once (its tracks were already checked equal).
- `FRAME_STRIDE` default 1 -> 2 (it was 2 in every run, set by `run_config`).
- The probe cache left `loader.py` for `run_config.cached_probes`.
- The replay JSON record (`ReplayRecord`, settle times) became `ReplayHistory` arrays in one checkpoint.
- The cached stages live in `run_config.py`, not `checkpoints.py`: they need `RunSetup`, so `checkpoints.py` stays generic.
- Folder constants (`*_DIR`) are left out of the checkpoint key: `DATA_DIR`'s drive letter came out as `C:` or `c:` depending on how Python was started, so the key changed and every checkpoint was missed.
- Checked: `check_data` + `plot_data` match the old report (only the wording about caching differs). The replay saved 2 estimates before it was stopped (5 s: 25 s compute, 6 s: 10 s). Batch rerun pending.


## 15 - 2026-12-08: Step 5: online replay
- Decisions (interviewed, `online_plan.md`):
  - additions only, so the batch path is unchanged;
  - standalone: frames are decoded and tracked live, with no track or scan caches;
  - chunked votes: each 1 s chunk of i is scanned once with `scan_pair` and added to a running sum per pair, then `solve_offsets` runs on the sums.
- Viewing (interviewed): a live matplotlib window redraws after each estimate. A JSON record is saved after each estimate, and `plot_replay.py` redraws the report and figures from it.
- Renumbered: multi-view groups -> Step 6, bundle adjustment -> Step 7.
- `OnlineTracker` (tracker.py): `track_camera`'s loop body run one frame at a time, with a 150-frame buffer (the chunk + 2 x 60-frame reach). With a full-window buffer its tracks match `track_camera` exactly (90-frame check).
- The record and its I/O live in `analysis.py`, not `run_config.py`: run_config imports reports, which needs the record.
- Smoke run (7 s, 6 cameras, 3 estimates): ~11 s of compute per estimate, flat (scan 7.1, track 2.1, decode 1.5, solve 0.3 s). Errors fall from 79 frames at 5 s to 3.7 frames at 7 s.


## 14 - 2026-12-03: Design and results documents
- `design.md`: the high-level choices with their reasons and rejected alternatives, and a mermaid flowgraph of Steps 0-6 (data, caches and checks).
- `results.md`: a plain-language overview for a new reader: the method in four steps, results table, five key figures (12 cameras), status, next steps, how to run.
- `README.md` and `temporal_notes.md` (human-owned) left unchanged; their outdated lines listed for the user.
- Spec: Step 3 status at 12 cameras (24 of 41 exact, 36 within 1 frame).


## 13 - 2026-12-03: Step 4 coordinate ascent and figures
- Coordinate ascent after RANSAC, on the same score: each camera moves to its best offset on the pair grid (+/-60 frames, no new setting), others held, until none moves. Covers a camera whose every top peak is wrong, which no tree of top peaks places. `camera_scores` scores only the moved camera's pairs (the rest are constant); shared with the score-slice figure.
- Results unchanged on 6 and 12 cameras (the ascent moves nothing); hard case (00_02 without its two good pairs) 7.6 -> 1.5 frames off. Same answer for 50 seeds.
- Six figures from `check_offsets.py` (interviewed): curves centred on the solution, score slices, camera errors, pair matrix (Step 3 error above the diagonal, Step 4 status below), recording spans in true time, motion traces with a third column corrected by the estimate.
- Curve grids (Steps 3 and 4) now share one scale (votes / mean), 6 columns, labels on the outer panels only, ticks clear of the grid ends.
- Motion signal cached (`cache/motion/`, key = window + scale): check_data 33 s -> 1 s on repeat.


## 12 - 2026-12-03: Step 4: camera offsets from the vote curves
- Plain or reweighted least squares rejected: 2 of 00_02's 4 pairs are bad, so a fit started from plain least squares (00_02 at -21 vs -14) can settle on the near outlier. A triangle filter needs triangles and gives no offsets; kept only as a report diagnostic.
- RANSAC over random spanning trees of top peaks; each tree scored by the summed normalized votes (votes / mean) of every pair at the offsets it implies, not by inlier counts: in both bad pairs the truth was a lower peak (00_02-00_13: +28 at 98%). Replaces a planned retry-the-next-peak loop: one objective, no join rule.
- Refit: each pair's candidate peak (local maxima, `PEAK_EXCLUSION` apart, now in `association.py`) nearest the best tree, within 2 frames, weighted by its strength; else rejected. Unjoined cameras are NaN.
- `runner_up` now = the second candidate peak, so the peak's shoulder no longer counts (was the "widen `PEAK_EXCLUSION`" item).
- Scan subset (`SCAN_CAMS`, duration, stride) and `scan_run` moved to `run_config`, shared by `check_associations.py` and `check_offsets.py`.
- 6 cameras: every camera within 0.59 frames (19.6 ms), RMS 0.37; plain least squares 7.3 frames worst. All 14 pairs kept, the two bad ones at their 2nd and 3rd peaks. Same for 50 seeds, even at 20 trees.
- 12 cameras (41 pairs, 224 s cold scan): every camera within 0.57 frames (19.0 ms), RMS 0.28; plain 18 frames worst. All 41 kept, 5 at a lower peak (4 of them were top peaks at the +60 edge), all near the truth.
- Triangle check would have hurt: 00_01-00_13 has a correct top peak but closes 0 of 3 triangles (its partners' peaks are wrong).
- Limit: with 00_02's two good pairs removed, no tree proposes its true offset (7.6 frames off); fixed in #13.


## 11 - 2026-12-03: SIFT removed, Step 3 hands over curves
- SIFT code, scripts, helpers, caches (`descriptors/`, `tuning/`) and results deleted; recoverable from git. Notes #7-8 keep what was learned.
- Step 3 is a rough first guess; Step 4 resolves the ambiguity. `PairOffset` now holds only the vote curve; `associations_at(delta)` gives the consistent pairs at any offset (the scan's per-offset step, shared via `_prepare_pair` / `_consistent_pairs`), to call at Step 4's solved offsets rather than at each pair's own peak.
- Checked on 00_00-00_24: same peak, strength and association count (7478) as before the split.
- Spec and roadmap rewritten to the current state, with a Step 4 handoff section.


## 10 - 2026-12-03: First Step 3 check, scan start moved into the window
- First check (6 cameras, 14 pairs, first 10 s, stride 2, 112 s): 9/14 exact, 13/14 within 1 frame; 00_02-00_21 failed (+52 vs +43). Strength 2.2-4.8; weakest on 00_02 (615 moving tracks, median length 9).
- Vote floors rose with the offset, and all four 1-frame misses were +1. Likely cause: the scan started at the track window start, so negative offsets compared i with frames before j's tracks began (or with its sparse first tracks).
- Fix (no new setting): `scan_frames` starts and ends i's scan `offset_reach` (60 frames) inside the window; `offset_reach` is now shared with `offset_grid`.
- Rerun: about the same, 9/14 exact, 12/14 within 1 frame. Better: 00_00-00_24 exact (strength 2.4 -> 3.5), flatter floors on the 00_00 and 00_13 pairs, misses no longer all +1. Worse: 00_02-00_13 peaks at the grid edge (+60 vs +27); 00_02-00_21 still off (+50 vs +43).
- So missing j data was not the main cause. The remaining tilt is on 00_02's pairs: tiny true peaks (7-9 votes; 615 moving tracks, median length 9) against a floor that likely grows with scene motion over time (j's moving tracks rose 10-20% with the 2 s shift). Unconfirmed; the chance-level model (a x C(delta)) would test it. Left open.
- Decision: move on to least squares, which should reject such pairs: 00_02's two good pairs agree with the rest (-14 + 8 = -6 = 00_00-00_24), the bad ones do not.
- Grid mismatch test (3 pairs, truth a frame off the even grid): every peak +1, the best possible; the speed allowance lowered strength (2.7-3.0 vs 4.7-5.8 without). Decision deferred until after the rerun.
- Runner-up at peak +/-4 frames on most pairs: the peak's shoulder, as `PEAK_EXCLUSION` (3) is narrower than the peaks.
- Docs: the grid has 121 offsets (reach 60 frames), not 123.


## 9 - 2026-12-03: Step 3 rework: geometry-led offset vote
- Step 3 is now association + pair offset from epipolar geometry alone, merging the old Steps 3 and 4. With one unknown per pair, RANSAC becomes an exhaustive 1-D vote over whole-frame offsets within +/-2 * max offset. Later steps renumbered (4 least squares, 5 groups, 6 BA).
- SIFT code frozen in `timing_pipeline/_archive_step3_sift/` and `scripts/_archive_step3_sift/` (with its helpers, so live helpers do not import it); delete later if unused. Geometry helpers moved to `step3_association/geometry.py`; `moving_track_ids` to geometry and `tracks_in_frames` to the tracker, since the pipeline needs them.
- Moving tracks only on both sides (static ones agree with every offset). Pass = epipolar distance < 4 px + j's speed x half the grid step: real offsets fall between grid points, and fast tracks (the most informative) would otherwise fail everywhere. Consistent = passes at >= 10 frames and at half the spanned frames (median rule of notes #8).
- Vote: each track of i spreads 1 over the offsets where it has a consistent partner, so along-epipolar tracks vote thinly with no threshold. Peak = offset; strength = peak / mean; associations = consistent pairs at the peak (many-to-many).
- Track samples compared directly (exact at whole-frame offsets); splines kept for sub-frame refinement. Per-pair cache, key hash in the file name so other settings (grid test) do not overwrite it.
- Check: 6 tuning cameras (14 pairs), 10 s, stride 2 (~5 min cold). Grid mismatch test: odd true offsets scanned on even offsets only (truth a full frame off the grid), allowance on and off, as a stand-in for sub-frame offsets.
- Timing on 00_00-00_24 (10 s): 30 s at stride 1 (peak exact, strength 2.6), 17 s at stride 2 (1 frame off, 2.4).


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
