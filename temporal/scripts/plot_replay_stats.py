"""Report and draw run_replay_stats.py's repeated replay runs: accuracy and compute statistics across them.

1. Load every run's replay history (raises if run_replay_stats.py has not completed it with the current CONFIG).
2. Report one row per run (the last estimate's errors, when it settled and locked, its compute), then the
   mean, std, min and max across the runs.
3. Figures: each run's worst camera error against replay time, and each run's compute per estimate.

The cameras, duration and seeds are run_replay_stats.py's (imported, so the two always match).

Output: results/replay_stats/.

Usage (from the repo folder):
    python temporal/scripts/plot_replay_stats.py
"""
import os
import sys

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.analysis import replay_summary  # noqa: E402
from temporal.scripts.helpers.figures import plot_run_compute, plot_run_errors  # noqa: E402
from temporal.scripts.helpers.reports import report_replay_runs  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    in_camera_order, load_replay_history, report_to_file, results_path, setup_run)
from temporal.scripts.run_replay import SOLVED_CAMS  # noqa: E402
from temporal.scripts.run_replay_stats import STATS_DURATION, is_complete, run_seeds  # noqa: E402


#========================================#
# CONFIG
#========================================#

NAME = "replay_stats"       # results folder






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Load every run's history, report the runs and their statistics, and save the two figures."""
    with report_to_file(NAME):
        cams = in_camera_order(SOLVED_CAMS)
        seeds = run_seeds()
        setups = [setup_run(STATS_DURATION, seed) for seed in seeds]
        incomplete = [seed for seed, setup in zip(seeds, setups) if not is_complete(setup, cams)]
        if incomplete:
            raise FileNotFoundError(f"no complete replay history for seeds {incomplete} with the current CONFIG: "
                                    "run run_replay_stats.py first")
        histories = [load_replay_history(setup, cams) for setup in setups]
        injected = [setup.injected for setup in setups]
        print(f"{len(cams)} cameras, {STATS_DURATION:g} s of video per run")

        # Report
        report_replay_runs(seeds, [replay_summary(history, run_injected)
                                   for history, run_injected in zip(histories, injected)], setups[0].fps)

        # Figures
        print("\nFigures:")
        plot_run_errors(histories, injected, seeds, results_path(NAME, "errors.png"))
        plot_run_compute(histories, seeds, results_path(NAME, "compute.png"))


if __name__ == "__main__":
    main()
