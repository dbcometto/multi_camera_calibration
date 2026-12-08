"""Report and draw run_replay.py's estimates (it saves them after each one, so a stopped run works too).

1. Load the replay history and the motion signal (raises if run_replay.py has not saved them with the current CONFIG).
2. Report one row per estimate (each camera's error against the injected truth), then the last estimate
   as plot_batch does: camera offsets and how each pair fits (solved again on the summed votes, 0.2 s).
3. Figures: the convergence (each camera's error against replay time), then plot_batch's figures on the
   last estimate: vote curves, score slices, camera errors, the scanned frames in true time (up to the last
   estimate's chunk), and the motion signal corrected by the truth and by the estimate.

The cameras and duration are run_replay.py's CONFIG (imported, so the two always match).

Output: results/replay/.

Usage (from the repo folder):
    python temporal/scripts/plot_replay.py
"""
import os
import sys

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.analysis import plain_offsets, triangle_closures  # noqa: E402
from temporal.scripts.helpers.figures import (  # noqa: E402
    plot_alignment, plot_offset_curves, plot_offset_errors, plot_replay, plot_score_slices, plot_timeline)
from temporal.scripts.helpers.reports import (  # noqa: E402
    report_camera_offsets, report_pair_fits, report_replay_table)
from temporal.scripts.helpers.run_config import (  # noqa: E402
    cached_motion, in_camera_order, load_replay_history, report_to_file, results_path, setup_run)
from temporal.scripts.run_replay import REPLAY_DURATION, SOLVED_CAMS, scanned_frames  # noqa: E402
from temporal.timing_pipeline.step4_offsets.offsets import solve_offsets  # noqa: E402


#========================================#
# CONFIG
#========================================#

NAME = "replay"             # results folder






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Load the replay history and motion signal, report every estimate and the last one, and save the six figures."""
    with report_to_file(NAME):
        setup = setup_run(REPLAY_DURATION)
        cams = in_camera_order(SOLVED_CAMS)
        history = load_replay_history(setup, cams)
        signals = cached_motion(setup, cams, scanned_frames(setup), compute_missing=False)
        results = history.results
        solution = solve_offsets(results, cams)                 # the last estimate's solve, again
        baseline = plain_offsets(results, cams)

        # Reports
        report_replay_table(history, setup.injected)
        print(f"\nLast estimate, at {history.times[-1]:.1f} s of video (every chunk's votes summed):")
        report_camera_offsets(solution, baseline, setup.injected)
        report_pair_fits(solution, results, setup.injected, triangle_closures(results))

        # Figures
        print("\nFigures:")
        plot_replay(history, setup.injected, results_path(NAME, "convergence.png"))
        plot_offset_curves(results, solution, setup.injected, results_path(NAME, "curves.png"))
        plot_score_slices(results, solution, setup.injected, results_path(NAME, "scores.png"))
        plot_offset_errors(solution, baseline, setup.injected, results_path(NAME, "errors.png"))
        plot_timeline(solution, setup.injected, scanned_frames(setup, len(history.times)),
                      results_path(NAME, "timeline.png"))
        plot_alignment(signals, setup.injected, results_path(NAME, "motion.png"), estimated=solution.offsets)


if __name__ == "__main__":
    main()
