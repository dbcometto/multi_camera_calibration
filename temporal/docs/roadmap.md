# Roadmap
*Written by Claude*


## Build order
1. ~~Step 0: data loader + checks~~ (done)
2. ~~Step 1: KLT tracks per camera, bridging short blank runs~~ (done)
3. ~~Step 2: least-squares cubic B-spline per track~~ (done)
4. Step 3: associate tracks across cameras
5. Step 4: pairwise offset scan
6. Step 5: least squares for offsets, then evaluation against the injected dict
7. Optional: bundle adjustment of 3D splines + offsets


## Open items
- Sub-frame offset injection (TODO in `draw_offsets`)
- Swap in estimated poses from `results/pipeline_result.json` (hook documented in `load_calibration`)
- Tune the tracking settings (corner cap, top-up rate, FB threshold) once Steps 3–4 show what they need
- Revisit `KNOT_SPACING` (2 frames) if Step 4 wants more smoothing; held-out error was lowest at 2 of {2, 3, 4}
- Spline derivatives (velocity) for Step 5 gradients: not exposed yet (power-basis coefficients make it a one-liner)


## Known issues
- Encoder keyframe pulses and brightness steps follow file frame numbers (see notes #2).
- Blank filler frames in some cameras (00_04: 6, 00_07: 5, 00_18: 28 in the full window); each has one run over `MAX_BRIDGE`, which ends every track. Coverage then rebuilds over several seconds, like at the window start (00_07: 22% fewer observations).
- Bridging long blank runs again would leave knot intervals without samples and make spline fits singular (NaN).
- Cold tracking is CPU-bound (~5.5 min for 12 cameras at `DOWNSCALE=2` on a 4-core laptop); the process pool gives only ~2× over one process.
- FFmpeg prints h264 errors at the end of each truncated file; harmless.
- Random offsets depend on camera order as well as seed.
- The track cache does not notice changes to the tracking code: delete `temporal/cache/tracks/` after editing `tracker.py`.
