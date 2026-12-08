"""Run Step 5, the online replay: Steps 1-4 as the frames arrive, with a new estimate every second.

Each of SOLVED_CAMS is tracked frame by frame over REPLAY_DURATION; after every second of video the newest
chunk is scanned and the offsets are solved again on the summed votes. A live window draws each camera's
error against the truth after each estimate, and the estimates so far are saved (cache/replay/) each time,
so a stopped run keeps them. plot_replay.py reports and draws them (with this CONFIG, imported).

No tracks or scans are cached: a replay stands in for a live run. It runs ~10x slower than real time
(~10 s of compute per second of video at 6 cameras, the scan ~65% of it). Before it starts, each camera's
motion signal over the scanned frames is cached (~3 s per camera) for plot_replay's motion figure.

Usage (from the repo folder):
    python temporal/scripts/run_replay.py
"""
import os
import sys

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.figures import LiveReplayFigure  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    CAMS, MAX_OFFSET, RunSetup, cached_motion, in_camera_order, replay_and_save, setup_run)
from temporal.timing_pipeline.step5_replay.replay import chunk_frames  # noqa: E402


#========================================#
# CONFIG
#========================================#

# The reference 00_00 must be included; run_config's CAMS for all 12 (41 pairs)
SOLVED_CAMS = ["00_00", "00_02", "00_13", "00_21", "00_24", "00_29"]   # 14 pairs within 90 deg, 21-87 deg apart
REPLAY_DURATION = 20.0      # s of video: 15 estimates at 1 s, from 5 s on (599 frames; the first and last 2 s are margin)






#========================================#
# MAIN
#========================================#

def scanned_frames(setup: RunSetup, n_chunks: int | None = None) -> range:
    """The reference's local frames the replay scans: all its chunks, or the first n_chunks (one per estimate)."""
    chunks = chunk_frames(setup.windows[CAMS[0]], MAX_OFFSET, setup.fps)[:n_chunks]
    return range(chunks[0].start, chunks[-1].stop)


def main() -> None:
    """Cache the motion signal, replay, saving and drawing every estimate, then keep the live window open."""
    setup = setup_run(REPLAY_DURATION)
    cams = in_camera_order(SOLVED_CAMS)
    if not chunk_frames(setup.windows[cams[0]], MAX_OFFSET, setup.fps):
        raise ValueError(f"REPLAY_DURATION {REPLAY_DURATION:g} s leaves no chunk to scan "
                         "(the largest tested offset is cut from each end)")

    # Motion signal over the scanned frames, for plot_replay (cached, so a rerun skips it)
    cached_motion(setup, cams, scanned_frames(setup))

    # Replay: save and draw each estimate as it arrives
    live = LiveReplayFigure()
    history = replay_and_save(setup, cams, lambda history: live.update(history, setup.injected))

    print(f"Replayed {REPLAY_DURATION:g} s: {len(history.times)} estimates saved; run plot_replay.py for the report "
          "and figures.  Close the live window to finish.")
    live.keep_open()


if __name__ == "__main__":
    main()
