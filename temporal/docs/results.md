# Results Overview
*Written by Claude, 2026-12-03*

**In one line:** from ordinary video of people moving, we recover each camera's clock offset to within 19 ms (about half a frame) on all 12 cameras, with no manual matching.


## What problem this solves
Several cameras film the same scene, but their clocks are not in sync: each camera's video is shifted in time by an unknown amount (its *offset*). We know where every camera is and how its lens behaves. We want each camera's offset, so all the videos can be lined up in time.

The test data (CMU Panoptic, 12 HD cameras) is already in sync, so we shift each camera ourselves by a random amount (up to 1 s) and check whether the pipeline gets it back.


## How it works (simply)
1. **Follow points in each video.** Corners on people and objects are tracked from frame to frame, giving thousands of short paths per camera.
2. **Compare every pair of cameras.** For two cameras that see the same area, we know where a point seen in one *could* appear in the other: somewhere on a known line (the *epipolar line*). This only holds when both images show the same instant. So we slide one camera's video against the other, one frame at a time, and count how many moving points land on their lines at each shift. The count peaks at the right shift.
3. **Combine all pairs into one answer.** Each pair only says "camera B is this far behind camera A", and some pairs are wrong. We look for the set of camera offsets that agrees best with every pair's whole curve of counts, so a pair whose true answer was a close second still helps.
4. **Report and check.** Each camera's offset is compared with the shift we injected.

Steps 1-2 run once and are cached. Step 3 takes under a second.


## Results at a glance
| | 6 cameras | 12 cameras |
|---|---|---|
| Camera pairs compared | 14 | 41 |
| Pairs whose own best guess is right (within 1 frame) | 12 | 36 |
| **Largest camera error** | **0.59 frames (19.6 ms)** | **0.57 frames (19.0 ms)** |
| Typical camera error (RMS) | 0.37 frames (12.4 ms) | 0.28 frames (9.2 ms) |
| Simple averaging of the pairs, for comparison | 7.3 frames off | 18 frames off |
| Wrong pairs corrected by the combination step | 2 | 5 |

One frame is 33.4 ms. The current method works in whole frames, so about half a frame (16.7 ms) is the best it can do; we are at that limit.


## Key figures
From the 12-camera run before the code restructure (kept in `results/past/`; the method is unchanged).

### The cameras line up
Each row is one camera's "how much is moving" signal. Left: each camera's own clock (out of sync). Middle: corrected by the true shifts. Right: corrected by our estimate. The middle and right columns should look the same, and they do.

![Motion signal: own clock, true correction, our estimate](../results/past/check_offsets_all_cams_motion.png)

### Every camera's error
Blue dots are our errors; gray crosses are what simple averaging of the pairs would give. Right panel: our errors in ms, against the half-frame limit (gray band).

![Camera offset errors](../results/past/check_offsets_all_cams_errors.png)

### Every pair's evidence, lined up on the answer
One panel per camera pair: how many points agree at each shift, re-centred so our final answer is at 0. Good pairs peak at 0. Where a gray dot sits away from 0, that pair's own best guess was wrong, but its true answer (blue dot, at 0) was still a strong second peak, and the combination step used it.

![Vote curves centred on the solution](../results/past/check_offsets_all_cams_curves.png)

### Which pairs were wrong, and what we did with them
Above the diagonal: how far each pair's own best guess was from the truth, in frames (white or pale = right or 1 frame off; dark red = badly wrong). Below: whether the final answer used the pair's top guess (blue), a lower peak (orange) or rejected it (gray). Every dark red cell above has an orange twin below: all 5 wrong pairs were corrected.

![Pair matrix](../results/past/check_offsets_all_cams_matrix.png)

### How firmly each camera is pinned
For each camera: how the agreement score changes if only that camera's offset is moved. A single sharp peak at the dashed line means the camera's offset is well determined.

![Score slices](../results/past/check_offsets_all_cams_scores.png)


## Status
**Working**
- Steps 0-4: load and shift the videos, track points, fit smooth curves to the tracks, compare camera pairs, and solve for every camera's offset.
- All 12 cameras within 19 ms; the same answer for 50 random restarts (tested on the 6 cameras).
- Robust to wrong pairs: 5 of 41 pairs gave a wrong best guess; all were corrected.

**Known limits**
- **Half-frame resolution.** Pairs are compared at whole-frame shifts only, so errors up to ~17 ms remain.
- **Some pairs peak at the edge of the search range.** A bias in the counting (the background count rises with the shift on some pairs) causes most of the wrong guesses. The combination step hides it, but the cause is not fixed.
- **Thinly connected cameras are less certain.** A camera that overlaps with only 2-3 others is pinned less firmly, and we do not yet report a per-camera confidence.
- **Only 10 s of video is used** for the pair comparison (of ~50 s available).


## Next steps (in priority order)
1. **Step 6: group the same point across cameras.** At the solved offsets, find which tracks in different cameras are the same physical point, then join them across all cameras. This feeds the final refinement.
2. **Sub-frame accuracy.** Use the smooth track curves (already fitted) to compare cameras at fractional shifts, breaking the half-frame limit. Needs one decision first: how to inject a fractional test shift (relabel the clock, or interpolate frames).
3. **Fix the counting bias.** Subtract the count expected by chance at each shift, so wrong edge peaks disappear at the source.
4. **Per-camera confidence.** Report how sharply each camera's score peaks (the score-slice figure), to flag weakly determined cameras.
5. **Step 7: bundle adjustment.** Refine 3D point paths and all offsets together, starting from this answer.


## Running it
From the repo folder, with no arguments. Each "run" or "check" script computes and caches; its "plot" partner writes a report (`report.txt`) and figures to `temporal/results/<name>/`. Which cameras and how many seconds are set at the top of each run or check script.

| Command | What it does | Time |
|---|---|---|
| `python temporal/scripts/run_batch.py` | track and compare the 6 test cameras' pairs (10 s of video) | ~8 min first time, seconds after |
| `python temporal/scripts/plot_batch.py` | solve, report + six figures (`results/batch/`) | seconds |
| `python temporal/scripts/run_replay.py` | the online replay, with a live window (20 s of video) | ~3 min |
| `python temporal/scripts/plot_replay.py` | the replay's table + six figures (`results/replay/`) | seconds |
| `python temporal/scripts/run_replay_stats.py` | 5 replays of 10 s, one offset draw each, no window | ~5-10 min |
| `python temporal/scripts/plot_replay_stats.py` | per-run accuracy and compute + statistics + two figures (`results/replay_stats/`) | seconds |
| `python temporal/scripts/checks/check_<step>.py`, then `plot_<step>.py` | one step's check: `data`, `tracks`, `splines`, `associations` | ~1 min to ~5.5 min first time |

For all 12 cameras, set `SOLVED_CAMS = CAMS` in `run_batch.py` (~4 min more of comparing). Slow steps are cached in `temporal/cache/`; delete that folder after changing the pipeline code.


## Where to read more
- `design.md`: why each step is done the way it is, with a detailed flowgraph.
- `spec.md`: every function and setting, step by step.
- `roadmap.md`: open items and known issues.
- `notes.md`: the history of decisions and experiments.
