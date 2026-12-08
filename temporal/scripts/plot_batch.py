"""Report and draw run_batch.py's result: Step 4's camera offsets, solved from the cached pair scans.

1. Load the scans and motion signals run_batch.py cached (raises if they are missing).
2. Solve: a plain least-squares baseline on every pair's top peak, then solve_offsets (RANSAC over spanning
   trees, scored on the vote curves, coordinate ascent, weighted refit).
3. Report each camera's offset against the injected truth (for evaluation only), how each pair fits the
   solution, and each pair's triangle closures (a diagnostic).
4. Figures: vote curves centred on the solution, score slices per camera, camera errors, the pair matrix,
   the scanned window in true time, and the motion signal corrected by the truth and by the estimate.

The cameras and scan duration are run_batch.py's CONFIG (imported, so the two always match).

Output: results/batch/.

Usage (from the repo folder):
    python temporal/scripts/plot_batch.py
"""
import os
import sys

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.analysis import plain_offsets, triangle_closures  # noqa: E402
from temporal.scripts.helpers.figures import (  # noqa: E402
    plot_alignment, plot_offset_curves, plot_offset_errors, plot_pair_matrix, plot_score_slices, plot_timeline)
from temporal.scripts.helpers.reports import report_camera_offsets, report_pair_fits  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    cached_motion, cached_scans, in_camera_order, pairs_of, report_to_file, results_path, scan_range, setup_run)
from temporal.scripts.run_batch import SCAN_DURATION, SOLVED_CAMS  # noqa: E402
from temporal.timing_pipeline.step4_offsets.offsets import N_HYPOTHESES, solve_offsets  # noqa: E402


#========================================#
# CONFIG
#========================================#

NAME = "batch"              # results folder






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Load the checkpoints, solve, report against the truth, and save the six figures."""
    with report_to_file(NAME):
        setup = setup_run()
        cams = in_camera_order(SOLVED_CAMS)
        frames = scan_range(setup, SCAN_DURATION)
        results = cached_scans(setup, pairs_of(setup, cams), frames, compute_missing=False)
        signals = cached_motion(setup, cams, frames, compute_missing=False)
        print(f"Subset: {len(cams)} cameras, {len(results)} pairs, {len(frames) / setup.fps:g} s ({len(frames)} "
              f"frames) from local frame {frames.start}")

        # Solve: the plain baseline, then the robust solve
        baseline = plain_offsets(results, cams)
        solution = solve_offsets(results, cams)
        print(f"Solved {len(cams)} camera offsets from {len(results)} pairs ({N_HYPOTHESES} spanning trees)")

        # Reports
        report_camera_offsets(solution, baseline, setup.injected)
        report_pair_fits(solution, results, setup.injected, triangle_closures(results))

        # Figures
        print("\nFigures:")
        plot_offset_curves(results, solution, setup.injected, results_path(NAME, "curves.png"))
        plot_score_slices(results, solution, setup.injected, results_path(NAME, "scores.png"))
        plot_offset_errors(solution, baseline, setup.injected, results_path(NAME, "errors.png"))
        plot_pair_matrix(results, solution, setup.injected, results_path(NAME, "matrix.png"))
        plot_timeline(solution, setup.injected, frames, results_path(NAME, "timeline.png"))
        plot_alignment(signals, setup.injected, results_path(NAME, "motion.png"), estimated=solution.offsets)


if __name__ == "__main__":
    main()
