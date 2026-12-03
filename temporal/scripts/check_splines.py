"""Check Step 2: least-squares cubic B-splines per track.

1. Load, inject offsets and track every camera, as check_tracks.py (tracks come from its cache).
2. Fit a spline to every track and time the fit.
3. Print per-camera spline stats. For moving tracks: the fit RMS, and the
   held-out error, from refitting with every few samples hidden and measuring
   the error at the hidden samples. Similar values mean the knot spacing
   neither overfits LK noise nor smooths away real motion.
4. Figure: one fast track per camera, its samples and spline over about a second.

Usage (from the repo folder):
    python temporal/scripts/check_splines.py
    python temporal/scripts/check_splines.py --knot-spacing 3
"""
import argparse
import os
import sys
import time

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.figures import plot_examples  # noqa: E402
from temporal.scripts.helpers.reports import report_splines  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    RESULTS_DIR, add_track_arguments, report_to_file, track_run)
from temporal.timing_pipeline.step2_splines.splines import KNOT_SPACING, fit_cameras  # noqa: E402


#========================================#
# CONFIG
#========================================#

# NOTE: cameras, offsets, the window and the figure settings are shared (helpers/)
EXAMPLES_FIGURE_NAME = "check_splines_examples.png"
REPORT_NAME = "check_splines.txt"   # copy of everything printed






#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from run_config, the tracker or the splines."""
    parser = argparse.ArgumentParser()
    add_track_arguments(parser)
    parser.add_argument("--knot-spacing", type=int, default=KNOT_SPACING,
                        help="smallest gap between knots (frames)")
    return parser.parse_args()


def main() -> None:
    """Run the check, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, REPORT_NAME)
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def run(args: argparse.Namespace) -> None:
    """Track (cached), fit every camera's splines, report them, and save the examples figure."""
    run_start = time.time()
    _, _, tracks = track_run(args)

    # Splines
    fit_start = time.time()
    splines = fit_cameras(tracks, args.knot_spacing)
    print(f"\nFitted splines for {len(splines)} cameras in {time.time() - fit_start:.0f} s")
    report_splines(tracks, splines, args.knot_spacing)

    # Figure
    print("\nFigures:")
    plot_examples(tracks, splines, os.path.join(RESULTS_DIR, EXAMPLES_FIGURE_NAME))
    print(f"\nDone in {time.time() - run_start:.0f} s")


if __name__ == "__main__":
    main()
