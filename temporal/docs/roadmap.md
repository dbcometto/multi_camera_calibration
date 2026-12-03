# Roadmap
*Written by Claude*


## Build order
1. ~~Step 0: data loader + checks~~ (done)
2. Step 1: KLT tracks per camera, skipping blank frames
3. Step 2: cubic spline per track
4. Step 3: associate tracks across cameras
5. Step 4: pairwise offset scan
6. Step 5: least squares for offsets, then evaluation against the injected dict
7. Optional: bundle adjustment of 3D splines + offsets


## Open items
- Restyle existing code to `style.md` (section headers, config sections, type hints, named constants for `16`, `300`, `0.5`, ...)
- Sub-frame offset injection (TODO in `draw_offsets`)
- Swap in estimated poses from `results/pipeline_result.json` (hook documented in `load_calibration`)


## Known issues
- Encoder keyframe pulses and brightness steps follow file frame numbers (see notes #2).
- Blank filler frames in some cameras (e.g. 00_04, 00_07).
- FFmpeg prints h264 errors at the end of each truncated file; harmless.
- Random offsets depend on camera order as well as seed.
