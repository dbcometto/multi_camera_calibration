"""Step 5: Replay. Steps 1-4 run online: the camera offsets estimated again as the frames arrive.

The recorded videos are played back frame by frame, and every UPDATE_INTERVAL the offsets are
estimated from only the frames seen so far:

1. Every camera's frames are read together, local frame k at a time (iter_frames per camera, zipped).
2. Each camera has an OnlineTracker: Step 1's KLT steps applied to one frame at a time. It keeps
   only the last few seconds of observations.
3. Camera i's scan frames (scan_frames) are cut into chunks of UPDATE_INTERVAL. A chunk is
   scanned once every camera has frames up to its end plus the largest tested offset
   (offset_reach, 2 s). So an estimate at time T uses only frames before T, and arrives 2 s
   after its chunk ends.
4. Each pair's chunk scan (Step 3's scan_pair) is added to that pair's running vote total.
5. solve_offsets (Step 4) on the totals gives the estimate at that moment; it is yielded right away.
6. With NARROW_SCAN, once LOCK_ESTIMATES estimates in a row agree (every camera within
   LOCK_TOLERANCE), each later chunk scans a pair only within NARROW_REACH of the offset the
   latest estimate predicts for it, re-centred every chunk; it stays locked.
   NOTE: a track then spreads its one vote over a few offsets instead of up to all of them, so
   locked chunks weigh more near the estimate, and a biased estimate can reinforce itself.

Each update tracks one interval of new frames, scans one chunk (scan_pair cuts the tracks to the
chunk +/- the reach), rebuilds tracks from a fixed-size buffer and solves on fixed-size curves,
so its cost does not grow with the elapsed time (it still varies with the scene's motion).
"""
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import Camera, iter_frames
from temporal.timing_pipeline.step1_tracks.tracker import OnlineTracker
from temporal.timing_pipeline.step3_association.association import (
    PairOffset, offset_grid, offset_reach, scan_frames, scan_pair)
from temporal.timing_pipeline.step3_association.geometry import camera_pairs, fundamental_matrix
from temporal.timing_pipeline.step4_offsets.offsets import OffsetSolution, solve_offsets


#========================================#
# CONFIG
#========================================#

UPDATE_INTERVAL = 1.0           # s of camera i's frames per chunk, so also the time between estimates
NARROW_SCAN = True              # once locked, scan each pair only near its predicted offset; False = all, always
NARROW_REACH = 5                # frames either side of the predicted pair offset (11 of the 121 offsets)
LOCK_ESTIMATES = 3              # locked once this many estimates in a row ...
LOCK_TOLERANCE = 1.0            # frames: ... move no camera by more than this







#========================================#
# DATA
#========================================#

@dataclass
class ReplayEstimate:
    """The camera offsets as estimated at one moment of the replay."""
    time: float                                     # s since the window start, when the estimate is available
    chunk: range                                    # local frames of i just added
    n_chunks: int                                   # chunks summed so far
    results: dict[tuple[str, str], PairOffset]      # every pair's running vote totals
    solution: OffsetSolution                        # solve_offsets on the totals
    narrowed: bool                                  # this chunk was scanned near the predicted offsets only







#========================================#
# PIECES
#========================================#

def chunk_frames(window: dict[str, int], max_offset: float, fps: float) -> list[range]:
    """Camera i's scan frames (scan_frames) split into whole chunks of UPDATE_INTERVAL; a partial last chunk is dropped."""
    frames = scan_frames(window, max_offset, fps)
    length = int(round(UPDATE_INTERVAL * fps))                                      # frames
    return [range(start, start + length) for start in range(frames.start, frames.stop - length + 1, length)]


def add_votes(total: PairOffset | None, chunk: PairOffset) -> PairOffset:
    """A pair's running total with one more chunk's scan added (the chunk itself when there is no total yet).

    A narrowed chunk tests only some of the total's offsets; it adds nothing at the others.
    """
    if total is None:
        return chunk
    votes = total.votes.copy()
    votes[np.searchsorted(total.offsets, chunk.offsets)] += chunk.votes
    # NOTE: the n_moving sums count a track once per chunk it moves in
    return PairOffset(cam_i=total.cam_i, cam_j=total.cam_j, fps=total.fps, offsets=total.offsets, votes=votes,
                      n_moving_i=total.n_moving_i + chunk.n_moving_i, n_moving_j=total.n_moving_j + chunk.n_moving_j)


def is_settled(solutions: list[OffsetSolution]) -> bool:
    """True once the last LOCK_ESTIMATES solutions are all solved and moved no camera by more than LOCK_TOLERANCE."""
    if len(solutions) < LOCK_ESTIMATES:
        return False
    recent = np.array([[solution.offsets_frames[cam] for cam in solution.cams]
                       for solution in solutions[-LOCK_ESTIMATES:]])                # (L, C) frames
    return bool(np.all(np.isfinite(recent)) and np.all(np.abs(np.diff(recent, axis=0)) <= LOCK_TOLERANCE))


def narrowed_offsets(grid: np.ndarray, solution: OffsetSolution, cam_i: str, cam_j: str) -> np.ndarray:
    """The grid points (frames) within NARROW_REACH of the pair offset the solution predicts (all if unsolved)."""
    predicted = solution.offsets_frames[cam_j] - solution.offsets_frames[cam_i]     # frames
    if not np.isfinite(predicted):
        return grid
    centre = np.clip(round(predicted), grid[0] + NARROW_REACH, grid[-1] - NARROW_REACH)  # keeps the window on the grid
    return grid[np.abs(grid - centre) <= NARROW_REACH]


def iter_camera_frames(paths: dict[str, str], windows: dict[str, dict[str, int]]
                       ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    """Yield (k, {cam: gray}): every camera's local frame k together, until the first file runs out.

    Every window shares skip and n (frame_windows), so the cameras' local frames line up.
    """
    cams = list(paths)
    for frames in zip(*(iter_frames(paths[cam], **windows[cam]) for cam in cams)):
        yield frames[0][0], {cam: gray for cam, (_, _, gray) in zip(cams, frames)}







#========================================#
# REPLAY
#========================================#

def replay_offsets(cameras: dict[str, Camera], paths: dict[str, str], windows: dict[str, dict[str, int]],
                   fps: float, max_offset: float) -> Iterator[ReplayEstimate]:
    """Play the cameras' windows back frame by frame, yielding a ReplayEstimate after every chunk.

    paths: the replayed cameras, in the run's order (the first is the reference); cameras and
    windows may hold more. max_offset: bound on each camera's |s| (s).
    """
    cams = list(paths)
    pairs = camera_pairs({cam: cameras[cam] for cam in cams})
    fundamentals = {(cam_i, cam_j): fundamental_matrix(cameras[cam_i], cameras[cam_j]) for cam_i, cam_j in pairs}
    window = windows[cams[0]]
    chunks = chunk_frames(window, max_offset, fps)
    reach = offset_reach(max_offset, fps)                                           # frames
    grid = offset_grid(max_offset, fps)                                             # frames

    # Each tracker keeps enough for any chunk's scan: the chunk, and j's frames within the reach either side
    keep_frames = len(chunks[0]) + 2 * reach                                        # frames
    trackers = {cam: OnlineTracker(cameras[cam], fps, keep_frames) for cam in cams}

    totals = {pair: None for pair in pairs}
    solutions = []                                                                  # every estimate's solve so far
    locked = False
    frames = tqdm(iter_camera_frames({cam: paths[cam] for cam in cams}, windows), total=window["n"],
                  desc="Replaying", unit=" frame", leave=False)
    for k, grays in frames:
        for cam, gray in grays.items():
            trackers[cam].add_frame(k, gray)

        # The next chunk is ready once every camera has frames up to its end plus the reach
        n_scanned = len(solutions)
        if n_scanned < len(chunks) and k == chunks[n_scanned].stop - 1 + reach:
            chunk = chunks[n_scanned]
            tracks = {cam: tracker.recent_tracks() for cam, tracker in trackers.items()}
            locked = locked or (NARROW_SCAN and is_settled(solutions))
            for cam_i, cam_j in tqdm(pairs, desc=f"Scanning chunk {n_scanned + 1}", unit=" pair", leave=False):
                offsets = narrowed_offsets(grid, solutions[-1], cam_i, cam_j) if locked else None
                scan = scan_pair(tracks[cam_i], tracks[cam_j], fundamentals[(cam_i, cam_j)], chunk, max_offset,
                                 offsets=offsets)
                totals[(cam_i, cam_j)] = add_votes(totals[(cam_i, cam_j)], scan)
            solutions.append(solve_offsets(totals, cams))
            yield ReplayEstimate(time=(k + 1 - window["skip"]) / fps, chunk=chunk, n_chunks=len(solutions),
                                 results=dict(totals), solution=solutions[-1], narrowed=locked)
