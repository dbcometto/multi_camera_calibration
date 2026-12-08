"""Report and draw check_splines.py's result: least-squares cubic B-splines per track.

1. Print per-camera spline stats. For moving tracks: the fit RMS, and the held-out error, from refitting
   with every few samples hidden and measuring the error at the hidden samples. Similar values mean the
   knot spacing neither overfits LK noise nor smooths away real motion.
2. Figure: one fast track per camera, its samples and spline over about a second.

Output: results/splines/.

Usage (from the repo folder):
    python temporal/scripts/checks/plot_splines.py
"""
import os
import sys

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.helpers.figures import plot_examples  # noqa: E402
from temporal.scripts.helpers.reports import report_splines  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    CAMS, cached_splines, cached_tracks, report_to_file, results_path, setup_run)
from temporal.timing_pipeline.step2_splines.splines import KNOT_SPACING  # noqa: E402


#========================================#
# CONFIG
#========================================#

NAME = "splines"            # results folder






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Load the tracks and splines, report them (with the held-out refits), and save the examples figure."""
    with report_to_file(NAME):
        setup = setup_run()
        tracks = cached_tracks(setup, CAMS, compute_missing=False)
        splines = cached_splines(setup, CAMS, compute_missing=False)
        report_splines(tracks, splines, KNOT_SPACING)

        # Figure
        print("\nFigures:")
        plot_examples(tracks, splines, results_path(NAME, "examples.png"))


if __name__ == "__main__":
    main()
