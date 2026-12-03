# Roadmap
*Written by Claude*


## Build order
1. ~~Step 0: data loader + checks~~ (done)
2. ~~Step 1: KLT tracks per camera, bridging short blank runs~~ (done)
3. ~~Step 2: least-squares cubic B-spline per track~~ (done)
4. ~~Step 3: candidate track pairs across cameras, appearance only (SIFT keypoints attached to tracks)~~ (done, under review: 3.9% recall against a 58-68% geometry-only ceiling, see notes #8)
5. Step 4: pairwise offset scan, per camera pair:
   - REWORK in planning (with another agent): geometry-led association merged into the scan, every moving track of i against the tracks of j at each tested offset; appearance optional as a weight. Measure accidental passes at wrong offsets first (the oracle only covers the true offset). The bullets below predate it
   - vote over a 1-frame grid of pair offsets `s_j - s_i` (within +/-2 * max offset); a candidate passes at an offset if its median epipolar distance is under 2 px + spline speed x half the grid step (needs spline velocity)
   - only informative candidates vote (pass at some offsets, fail at others), so static tracks do not flatten the peak; report the always-pass count as a check of F
   - inliers at the peak, then one-to-one, then sub-frame refinement
6. Step 5: least squares for offsets, then evaluation against the injected dict
7. Step 6: multi-view groups: union-find over Step 4's inliers; a conflict is two tracks of one camera that overlap in time
8. Step 7: bundle adjustment of 3D splines + offsets


## Open items
- Sub-frame offset injection (TODO in `_draw_start_frame`): a fractional clock label (`t = k / fps + phase`), no frame interpolation. Needed before testing Step 4 at sub-frame level. CONFLICTS with the loader TODO, which says sub-frame offsets need interpolation between frames; settle before implementing
- Step 3 offset transfer assumes a similar patch in both views (TODO in `transfer_tracks`): try an affine-adapted frame or a local homography if it costs recall on wide pairs
- Step 3 tuning (`tune_associations.py`, 6 cameras x 10 s): phase 1 done (notes #8); no lever closes the gap to the ceiling (best 6.4%). Phase 2 (combined runs) and the defaults are on hold pending the Step 3 + 4 rework. If appearance is kept: a loss breakdown (described -> matched -> consistent -> transferred) would show where recall is lost. `DESCRIBE_DISTANCE` not swept
- Swap in estimated poses from `results/pipeline_result.json` (hook documented in `load_calibration`)
- Tune the tracking settings (corner cap, top-up rate, FB threshold) once Steps 3-4 show what they need
- Revisit `KNOT_SPACING` (2 frames) if Step 4 wants more smoothing; held-out error was lowest at 2 of {2, 3, 4}
- Spline derivatives (velocity) for Step 5 gradients: not exposed yet (power-basis coefficients make it a one-liner)
- Style rules 18-19 (tqdm over 5 s, cache over 30 s), not yet applied to existing code:
  - `fit_cameras` (~38 s for 12 cameras): add a spline cache
  - `evaluate_pairs` in `check_associations.py` (~1 min per transfer setting): add a cache
  - `read_frame` in the matches figure: decodes from the file start to the chosen frame (can exceed 5 s) with no tqdm


## TODO notes in the code
- `step0_data/loader.py`, `_draw_start_frame`: offsets are rounded to whole frames (injected by skipping frames)
- `step3_association/association.py`, `transfer_tracks`: the offset transfer assumes a similar patch (scale and rotation only); try an affine-adapted frame or a local homography if it costs recall
- `scripts/check_associations.py`, `matches_figure`: the frame shown in camera j is the nearest frame, valid only while injected offsets are whole frames


## Known issues
- Encoder keyframe pulses and brightness steps follow file frame numbers (see notes #2).
- Blank filler frames in some cameras (00_04: 6, 00_07: 5, 00_18: 28 in the full window); each has one run over `MAX_BRIDGE`, which ends every track. Coverage then rebuilds over several seconds, like at the window start (00_07: 22% fewer observations).
- Bridging long blank runs again would leave knot intervals without samples and make spline fits singular (NaN).
- Cold tracking is CPU-bound (~5.5 min for 12 cameras at `DOWNSCALE=2` on a 4-core laptop); the process pool gives only ~2x over one process.
- FFmpeg prints h264 errors at the end of each truncated file; harmless.
- Random offsets depend on camera order as well as seed.
- The track cache does not notice changes to the tracking code: delete `temporal/cache/tracks/` after editing `tracker.py`. The same holds for `temporal/cache/descriptors/` and `descriptors.py`.
- Cross-view SIFT matching is weak here: on 00_00-00_24 (32 deg) only 8-25% of keypoint matches are epipolar-consistent, and the dome's repeating texture (identical dots and seams) gives many ambiguous static matches. Step 4 has to filter mostly outliers.
- Step 3 recall is far below the geometry-only ceiling (3.9% vs 58-68% on the tuning subset; only 2.3% of candidates consistent), and SIFT settings move it by at most ~2.5 points.
- Ground-truth calibration noise: correct static SIFT matches sit at a median 1.9 px epipolar distance, so tolerances under ~4 px reject good matches.
