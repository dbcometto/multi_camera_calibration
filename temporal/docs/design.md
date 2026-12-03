# Design
*Written by Claude*

The high-level choices behind the temporal pipeline and why they were made. `spec.md` has the current functions and settings, `notes.md` the history, `roadmap.md` what is left.


## Problem
- Estimate each camera's clock offset `s_c` (`local_time = true_time + s_c`) from natural scene motion, with intrinsics and extrinsics known.
- The reference (the first camera) has `s = 0`, so every offset is relative to it.
- Panoptic videos are already in sync, so offsets are injected (frames skipped at load) and the truth is kept for evaluation only. No pipeline step reads it.
- Everything is in whole frames (29.97 fps, 33.4 ms) until the final offsets, which are fractional.


## Flowgraph
Solid arrows are data, dotted arrows are caches and checks. Steps 5 and 6 are planned.

```mermaid
flowchart TD
    %% Inputs
    video[("Videos, 12 cameras<br/>29.97 fps, 1920x1080")]
    calib[("Calibration<br/>K, dist, R, t")]

    %% Step 0
    subgraph S0["Step 0: Data (loader.py)"]
        probe["probe_video / check_videos<br/>frame counts, common window"]
        inject["draw_offsets<br/>Gaussian s per camera, whole frames<br/>local frame k = file frame start_c + k"]
        windows["frame_windows<br/>same local time window for every camera"]
        frames["iter_frames<br/>sequential decode, gray frames, t = k / fps"]
        probe --> inject --> windows --> frames
    end
    video --> probe
    truth[["Injected truth<br/>evaluation only"]]
    inject -.-> truth

    %% Step 1
    subgraph S1["Step 1: Tracks (tracker.py)"]
        klt["KLT per camera<br/>Shi-Tomasi corners, LK forward + backward,<br/>FB error check, top-up detection"]
        blanks["Blank filler frames<br/>runs up to 2 bridged, longer runs cut every track"]
        undistort["undistort_points<br/>xy_undistorted for geometry"]
        klt --> blanks --> undistort
    end
    frames --> klt
    calib --> undistort
    trackcache[("cache/tracks")]
    undistort -.-> trackcache

    %% Step 2
    subgraph S2["Step 2: Splines (splines.py)"]
        spline["Cubic B-spline per track<br/>least squares, knots 2 frames apart"]
    end
    undistort --> spline
    spline -.->|"not used yet: sub-frame refinement"| refine

    %% Step 3
    subgraph S3["Step 3: Pair offset curves (geometry.py, association.py)"]
        pairs["camera_pairs<br/>optical axes within 90 deg: 41 of 66 pairs"]
        fund["fundamental_matrix per pair<br/>x_j^T F x_i = 0"]
        moving["Moving tracks only, both sides<br/>bounding box at least 10 px"]
        scanframes["scan_frames<br/>i's frames start 60 frames inside the window"]
        grid["For each tested offset delta<br/>-60 .. +60 frames, 1-frame grid"]
        pass["Pass test per point pair<br/>epipolar distance under 4 px + j speed x half step"]
        consistent["Consistent track pair<br/>passes at 10+ frames and at half the overlap"]
        votes["Votes: each track of i spreads 1 vote<br/>over the offsets where it has a partner"]
        curve["PairOffset: the whole vote curve<br/>normalized votes, candidate peaks"]
        pairs --> fund --> grid
        moving --> grid
        scanframes --> grid
        grid --> pass --> consistent --> votes --> curve
        refine["TODO: sub-frame refinement"]
    end
    calib --> pairs
    undistort --> moving
    scancache[("cache/associations<br/>one file per pair and settings")]
    curve -.-> scancache

    %% Step 4
    subgraph S4["Step 4: Camera offsets (offsets.py)"]
        cands["candidate_peaks per pair<br/>local maxima, 3 frames apart, strongest first"]
        tree["RANSAC: random spanning tree<br/>of top peaks, 500 trees"]
        treefit["fit_offsets on the tree<br/>exact: one offset per camera"]
        score["Curve score<br/>sum over ALL pairs of votes / mean<br/>at the implied offset s_j - s_i"]
        best["Best tree"]
        ascent["Coordinate ascent, same score<br/>one camera at a time over the grid,<br/>others held, until none moves"]
        pick["Per pair: candidate peak nearest the result<br/>kept if within 2 frames, else rejected"]
        refit["Weighted least squares on the kept peaks<br/>weights = each peak's strength"]
        solution["OffsetSolution<br/>s per camera, NaN if not joined;<br/>per pair: peak, rank, residual"]
        cands --> tree --> treefit --> score --> best
        best --> ascent --> pick --> refit --> solution
        tree -.->|"repeat"| tree
    end
    curve --> cands
    curve --> score
    curve --> ascent

    %% Steps 5-6 (planned)
    subgraph S56["Steps 5-6 (planned)"]
        assoc["associations_at the solved offsets<br/>track pairs per camera pair"]
        groups["Step 5: multi-view groups<br/>union-find over the associations"]
        ba["Step 6: bundle adjustment<br/>3D splines + offsets"]
        assoc --> groups --> ba
    end
    solution --> assoc
    spline --> ba

    %% Evaluation
    check[["check_offsets.py<br/>report + six figures vs the truth"]]
    solution -.-> check
    truth -.-> check
```


## Choices

### Data and evaluation
- **Inject offsets by skipping frames.** Exact whole-frame truth with no resampling artefacts. Sub-frame injection is an open item, since it needs a decision on interpolating frames.
- **Truth used only in the checks.** Every check compares against the injected offsets and a plain least-squares baseline, so each step shows how much it adds.
- **Stateless functions, state in the scripts.** Pipeline modules return data; the check scripts hold the run (`run_config` sets up cameras, windows, tracks and scans the same way for every script).
- **Caches keyed by every setting.** Tracks, pair scans and the motion signal are reused only if the window, frames and settings match. The key does not cover the code, so a cache is cleared by hand after a code change.

### Step 1: tracks
- **KLT with a forward-backward check.** Long point tracks on each camera's own clock; bad flow is cut, not kept.
- **Every track kept, static ones included.** Filtering by motion is the consumer's choice (Step 3 uses moving tracks only).
- **Short blank runs bridged, long ones cut.** Panoptic drops filler frames; bridging 1-2 keeps tracks whole, while longer gaps would leave spline intervals without samples.

### Step 2: splines
- **Least-squares cubic B-spline per track.** Smooths jitter and allows evaluation at fractional times, which sub-frame refinement and bundle adjustment will need. Steps 3-4 do not use it yet: at whole-frame offsets the samples line up exactly.

### Step 3: pair offset curves
- **Geometry only, no appearance.** Cross-view SIFT matched 3.9% of what geometry alone could reach (notes #8); the repeating dome texture and non-rigid people defeat descriptors. With known poses, the epipolar constraint associates and times in one test.
- **Exhaustive 1-D scan rather than an optimizer.** Each pair has one unknown, and its objective is non-convex and full of chance passes. Trying every offset on a 121-point grid is affordable (~17 s per pair over 10 s at stride 2) and cannot get stuck.
- **Moving tracks only.** A static point lies on its epipolar line at every offset, so it votes for all of them.
- **Tolerance from the calibration noise.** Correct static matches sit at a median 1.9 px, so 4 px. A real offset falls between grid points, so j's speed x half a step is added.
- **A soft vote with no threshold.** Each track of i spreads one vote over the offsets where it has a consistent partner. A track moving across the epipolar lines votes sharply; one moving along them passes almost everywhere and votes thinly.
- **Hand over the whole curve, not the peak.** Weak pairs often have the true offset as a close second peak (00_02-00_13: +28 at 98% of its +60 peak). Step 4 uses that.

### Step 4: camera offsets
- **Why not plain or reweighted least squares.** Two of 00_02's four pairs are wrong. Plain least squares puts it at -21 (truth -14), and a reweighted fit started there settles near the closer outlier.
- **Why not a triangle filter.** It needs triangles, gives no offsets, and misjudges good pairs: 00_01-00_13 has a correct peak but closes none of its 3 triangles. It is kept as a report column only.
- **RANSAC over spanning trees.** A tree is the fewest pairs that fix every camera, so each hypothesis is exact and cheap. With a random spanning tree per draw, 500 draws are far more than needed: the same answer came from 20.
- **Scored on the whole curves, not inlier counts.** A hypothesis scores the sum, over every pair, of its normalized votes at the implied offset. Near-miss pairs still add almost their full strength; a wrong pair adds only its floor. One objective, with no join or retry rule.
- **Coordinate ascent after RANSAC.** Trees only use top peaks, so a camera whose every top peak is wrong is never placed right. The ascent moves one camera at a time over the grid on the same score. It adds no setting and changes nothing when RANSAC is already right.
- **Refit on the nearest candidate peaks.** Each pair takes its local peak nearest the result (within 2 frames: whole-frame rounding over a tree's links), weighted by that peak's strength. This gives fractional offsets and a clear kept / rejected label per pair.
- **Unjoined cameras are NaN.** A camera that no kept pair links to the reference is reported as undetermined, not guessed.


## Results so far
| | 6 cameras | 12 cameras |
|---|---|---|
| Pairs (within 90 deg) | 14 | 41 |
| Step 3 top peaks within 1 frame | 12 | 36 |
| Step 4 largest error | 0.59 frames (19.6 ms) | 0.57 frames (19.0 ms) |
| Plain least squares largest error | 7.3 frames | 18 frames |
| Pairs rescued at a lower peak | 2 | 5 |


## Limits
- Whole-frame peaks put the floor near +/-0.5 frame (16.7 ms); sub-frame refinement with splines is the next accuracy step.
- The ascent moves one camera at a time, so two cameras wrong together are not fixed.
- A camera with few pairs is only weakly pinned (a flat score slice); no confidence is reported yet.
- Step 3's vote floor tilts with the offset on weak pairs, putting some peaks at the grid edge. Step 4 recovers them; the cause is untreated.
