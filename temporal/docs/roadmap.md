# Roadmap
*Written by Claude*


## Build order
1. ~~Step 0: data loader + checks~~ (done)
2. ~~Step 1: KLT tracks per camera, bridging short blank runs~~ (done)
3. ~~Step 2: least-squares cubic B-spline per track~~ (done)
4. ~~Step 3: rough pair offsets from an epipolar vote, and associations at any offset~~ (done, notes #9-11: 9/14 pairs exact, 12/14 within 1 frame)
5. ~~Step 4: camera offsets: RANSAC over spanning trees of top peaks, scored on the whole vote curves, coordinate ascent, then a strength-weighted refit on each pair's nearest candidate peak~~ (done, notes #12-13: 12 cameras all within 0.57 frames, RMS 0.28; 5 of 41 pairs rescued at lower peaks)
6. ~~Step 5: online replay: frame-by-frame tracking (`OnlineTracker`), a 1 s chunk scanned per update, votes summed per pair, `solve_offsets` on the sums; live figure + saved history~~ (done, note #15: ~10 s of compute per second of video at 6 cameras)
   - ~~Restructure: plain constants, script-side checkpoints, run / plot split~~ (done, note #16; batch rerun pending: `plot_batch` must match `results/past/check_offsets.txt`)
7. Step 6 (NEXT): multi-view groups: union-find over `associations_at` at the solved offsets (rounded to whole frames); a conflict is two tracks of one camera that overlap in time
8. Step 7: bundle adjustment of 3D splines + offsets


## Open items
- Step 3 follow-ups:
  - vote floor tilts with the offset on weak pairs (00_02's; notes #10). At 12 cameras, 4 pairs peak at the +60 grid edge (00_02, 00_04 and 00_07 with 00_13, and 00_07-00_21); Step 4 rescues them, but the floor is the cause. Likely cause: scene motion growing over time. Test and fix: subtract a chance level a x C(delta), C = sum over frames of n_i(k) x n_j(k + delta) moving points, a = median of votes / C. Alternative: a longer scan (20-30 s)
  - sub-frame refinement of a pair offset (splines: evaluate j at t + delta)
  - one-to-one choice among the associations (or leave it to Step 6)
  - speed allowance: lowered strength in the grid test (2.7-3.0 vs 4.7-5.8 without) with the same peaks; keep, drop, or use only the component across the epipolar line
  - scale to the full window (~30 s per pair per 10 s at stride 1)
- Step 4 follow-ups:
  - ~~a camera whose every top peak is wrong is never proposed by a tree~~ (done: coordinate ascent after RANSAC, notes #13; 00_02 without its good pairs 7.6 -> 1.5 frames off). Left: the ascent moves one camera at a time, so two cameras wrong together are not fixed
  - a camera with few pairs has a flat score slice (00_02 with 2 pairs: under 4 points of relief across the grid); report a confidence per camera (e.g. the slice's drop beyond the peak) if Step 6 needs it
  - a lower peak kept by chance (within 2 frames of the solution) enters the refit at its own strength; watch the "kept at a lower peak ... off it" count at 12 cameras
  - sub-frame offsets: the solved offsets are fractional, but the pair peaks are whole frames (Step 3 refinement)
- Step 5 follow-ups:
  - run `run_replay_stats.py` (5 seeds x 10 s, note #20) and record the spread of accuracy and compute here and in the spec
  - ~~the replay sits ~1 frame off at 13 s~~ (20 s run, note #17: 0.72 worst at 13 s, 0.64 at 19 s; every error positive, so the reference sits ~0.4 frames off: the whole-frame floor)
  - ~~narrow the offset grid after lock-on~~ (done, note #17: `NARROW_SCAN`; 7.0-8.5 s per estimate after the lock, vs 6-20 s before). Watch: locked chunks weigh more near the estimate, so a biased estimate can reinforce itself (no drift seen over 7 locked estimates); no re-widening if the estimate drifts to the window edge
  - profile one locked update: 11 offsets should make the scan ~1.5 s, so most of the ~7.5 s is likely decode + tracking (~3.6 s) and the per-pair setup (`_prepare_pair`, band index)
  - epipolar bands (`EPIPOLAR_BANDS`, note #17): exact but no faster yet (~200 ns per candidate vs ~7 ns per full-table entry). Next: precompute each row's line and line norm once per pair, so a candidate costs a few gathers (est. ~3x); or remove the bands
  - running counts instead of chunks, if chunk evidence proves too weak (a track moving across chunk borders votes once per chunk)
  - the live window does not respond between estimates (it only draws in `update`)
- Sub-frame offset injection (TODO in `_draw_start_frame`): a fractional clock label (`t = k / fps + phase`), no frame interpolation. CONFLICTS with the loader TODO, which says sub-frame offsets need interpolation between frames; settle before implementing
- Swap in estimated poses from `results/pipeline_result.json` (hook documented in `load_calibration`)
- Tune the tracking settings (corner cap, top-up rate, FB threshold) once Steps 3-4 show what they need
- Revisit `KNOT_SPACING` (2 frames) if more smoothing is needed; held-out error was lowest at 2 of {2, 3, 4}
- Spline derivatives (velocity): not exposed yet (power-basis coefficients make it a one-liner)
- Step 3 vote-curve figure: a peak at the grid edge (00_02-00_13 at +60) sits half outside its panel


## TODO notes in the code
- `step0_data/loader.py`, `_draw_start_frame`: offsets are rounded to whole frames (injected by skipping frames)
- `step3_association/association.py`, `scan_pair` and `associations_at`: whole frames only (sub-frame refinement with splines); associations are many-to-many (one-to-one choice)


## Known issues
- Encoder keyframe pulses and brightness steps follow file frame numbers (see notes #2).
- Blank filler frames in some cameras (00_04: 6, 00_07: 5, 00_18: 28 in the full window); each has one run over `MAX_BRIDGE`, which ends every track. Coverage then rebuilds over several seconds, like at the window start (00_07: 22% fewer observations).
- Bridging long blank runs again would leave knot intervals without samples and make spline fits singular (NaN).
- Cold tracking is CPU-bound (~5.5 min for 12 cameras at `DOWNSCALE=2` on a 4-core laptop); the process pool gives only ~2x over one process.
- FFmpeg prints h264 errors at the end of each truncated file; harmless.
- Random offsets depend on camera order as well as seed.
- The checkpoints notice CONFIG changes but not code changes: delete `temporal/cache/` (or the stage's folder: `tracks/`, `scans/`, `motion/`, `splines/`, `replay/`) after editing a pipeline step. Stale files from other configs are never deleted; clear the folder now and then.
- A plot script writes to a fixed `results/<name>/`, so a run with other cameras or durations overwrites the last report.
- Ground-truth calibration noise: correct static matches sit at a median 1.9 px epipolar distance, so tolerances under ~4 px reject good matches.
- Step 3 peaks are thin: strength 2.0-4.4 (peak / mean votes). Weakest on 00_02's pairs (615 moving, short tracks), which can be wrong; warning signs are a peak at the grid edge and strength near 2. Step 4 recovers them when the true offset is a lower peak.
