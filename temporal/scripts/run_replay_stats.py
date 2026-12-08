"""Run the online replay (Step 5) several times, each with a new draw of injected offsets, for statistics.

Each run replays run_replay.py's SOLVED_CAMS over STATS_DURATION with its own seed (SEED + run), with no
live window, and saves its history after every estimate (cache/replay/). A run whose saved history is
complete (one estimate per chunk) is skipped, so a stopped batch picks up where it left off.
plot_replay_stats.py reports and draws the runs (with this CONFIG, imported).

Each run takes ~1-2 min at 6 cameras over 10 s.

Usage (from the repo folder):
    python temporal/scripts/run_replay_stats.py
"""
import os
import sys

from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.run_config import (  # noqa: E402
    CAMS, MAX_OFFSET, SEED, RunSetup, in_camera_order, replay_and_save, saved_replay_history, setup_run)
from temporal.scripts.run_replay import SOLVED_CAMS  # noqa: E402
from temporal.timing_pipeline.step5_replay.replay import chunk_frames  # noqa: E402


#========================================#
# CONFIG
#========================================#

N_RUNS = 5                  # replay runs, one injected-offset draw each
STATS_DURATION = 20.0       # s of video per run: 6 estimates at 1 s, from 5 s on (the first and last 2 s are margin)






#========================================#
# MAIN
#========================================#

def run_seeds() -> list[int]:
    """The runs' seeds: SEED, SEED + 1, ... (the first run uses the shared offsets)."""
    return [SEED + run for run in range(N_RUNS)]


def is_complete(setup: RunSetup, cams: list[str]) -> bool:
    """True if a saved replay history for this setup has an estimate for every chunk."""
    history = saved_replay_history(setup, cams)
    n_chunks = len(chunk_frames(setup.windows[CAMS[0]], MAX_OFFSET, setup.fps))
    return history is not None and len(history.times) == n_chunks


def main() -> None:
    """Replay once per seed (skipping complete runs), saving every estimate."""
    cams = in_camera_order(SOLVED_CAMS)
    for seed in tqdm(run_seeds(), desc="Replay runs", unit=" run"):
        setup = setup_run(STATS_DURATION, seed)
        if not is_complete(setup, cams):
            replay_and_save(setup, cams)
    print(f"Replayed {N_RUNS} runs of {STATS_DURATION:g} s; run plot_replay_stats.py for the report and figures.")


if __name__ == "__main__":
    main()
