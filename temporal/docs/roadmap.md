# Roadmap
*Written by Claude*


## Build order
1. ~~Step 0: data loader + checks~~ (done)
2. ~~Step 1: KLT tracks per camera, bridging short blank runs~~ (done)
3. ~~Step 2: least-squares cubic B-spline per track~~ (done)
4. Step 3: association + pairwise offsets from epipolar geometry (replaces the appearance-only SIFT step, archived in `_archive_step3_sift/`, notes #8-9):
   - ~~1-frame grid scan over +/-2 * max offset, moving tracks only, speed-scaled tolerance, 1/n vote per track, peak + associations, per-pair cache~~ (done; first check: 9/14 exact, 13/14 within 1 frame, notes #10)
   - ~~scan i from `offset_reach` into the window~~ (done: removes comparisons with no j data; results about the same, notes #10)
   - widen `PEAK_EXCLUSION` (3 frames, narrower than the peaks: the runner-up is mostly the peak's shoulder)
   - speed allowance: lowered strength in the grid test (2.7-3.0 vs 4.7-5.8 without) with the same peaks; decide after the rerun (keep, drop, or across-line component only)
   - sub-frame refinement around the peak (splines: evaluate j at t + delta)
   - one-to-one choice among the associations at the peak (or leave it to Step 5)
   - scale to 12 cameras and the full window (cost: ~30 s per pair per 10 s at stride 1)
5. Step 4 (NEXT): least squares for offsets from the pair peaks (delta_ij = s_j - s_i, s_ref = 0), robust to bad pairs (e.g. 00_02-00_13), then evaluation against the injected dict. Linear, separate from bundle adjustment, which it initialises
6. Step 5: multi-view groups: union-find over Step 3's associations; a conflict is two tracks of one camera that overlap in time
7. Step 6: bundle adjustment of 3D splines + offsets


## Open items
- Step 3 vote floor tilts with the offset on weak pairs (00_02's: 00_02-00_13 peaks at the grid edge, 00_02-00_21 off by 7; notes #10). Likely cause: scene motion growing over time, so larger offsets meet busier stretches of j. To test and fix: subtract a chance level a x C(delta), C = sum over frames of n_i(k) x n_j(k + delta) moving points, a = median of votes / C; the overlay confirms or rules out the cause. Alternative: a longer scan (20-30 s) for more true votes
- Sub-frame offset injection (TODO in `_draw_start_frame`): a fractional clock label (`t = k / fps + phase`), no frame interpolation. Needed before testing Step 3 refinement at sub-frame level (the grid mismatch test stands in until then). CONFLICTS with the loader TODO, which says sub-frame offsets need interpolation between frames; settle before implementing
- Speed allowance uses j's full speed (an upper bound); only the component across the epipolar line matters, a refinement if fast along-line tracks raise the floor
- Appearance as an optional vote weight, if wide pairs give flat curves (the archived SIFT code). Delete `_archive_step3_sift/` (both folders) and `cache/descriptors/`, `cache/tuning/` if not needed
- Swap in estimated poses from `results/pipeline_result.json` (hook documented in `load_calibration`)
- Tune the tracking settings (corner cap, top-up rate, FB threshold) once Steps 3-4 show what they need
- Revisit `KNOT_SPACING` (2 frames) if Step 4 wants more smoothing; held-out error was lowest at 2 of {2, 3, 4}
- Spline derivatives (velocity) for Step 5 gradients: not exposed yet (power-basis coefficients make it a one-liner)
- Style rules 18-19 (tqdm over 5 s, cache over 30 s), not yet applied to existing code:
  - `fit_cameras` (~38 s for 12 cameras): add a spline cache


## TODO notes in the code
- `step0_data/loader.py`, `_draw_start_frame`: offsets are rounded to whole frames (injected by skipping frames)
- `step3_association/association.py`, `scan_pair`: whole-frame peak only (sub-frame refinement with splines); associations are many-to-many (one-to-one choice)


## Known issues
- Encoder keyframe pulses and brightness steps follow file frame numbers (see notes #2).
- Blank filler frames in some cameras (00_04: 6, 00_07: 5, 00_18: 28 in the full window); each has one run over `MAX_BRIDGE`, which ends every track. Coverage then rebuilds over several seconds, like at the window start (00_07: 22% fewer observations).
- Bridging long blank runs again would leave knot intervals without samples and make spline fits singular (NaN).
- Cold tracking is CPU-bound (~5.5 min for 12 cameras at `DOWNSCALE=2` on a 4-core laptop); the process pool gives only ~2x over one process.
- FFmpeg prints h264 errors at the end of each truncated file; harmless.
- Random offsets depend on camera order as well as seed.
- The track cache does not notice changes to the tracking code: delete `temporal/cache/tracks/` after editing `tracker.py`. The same holds for `temporal/cache/associations/` and `association.py`.
- Ground-truth calibration noise: correct static SIFT matches sit at a median 1.9 px epipolar distance, so tolerances under ~4 px reject good matches.
- Step 3 peaks are thin: strength 2.0-4.4 (peak / mean votes); 9/14 pairs exact, 12/14 within 1 frame. Weakest on 00_02's pairs (615 moving, short tracks), which fail when the floor tilts; warning signs are a peak at the grid edge and strength near 2.
- The archived SIFT check still writes `results/check_associations*`, over the new check's report.
- Archived (appearance-only Step 3): cross-view SIFT is weak here (8-25% of keypoint matches epipolar-consistent on a 32 deg pair; repeating dome texture) and recall was 3.9% vs a 58-68% geometry ceiling.
