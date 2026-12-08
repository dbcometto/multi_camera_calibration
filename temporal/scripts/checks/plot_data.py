"""Report and draw check_data.py's result: the load checks and the injected offsets.

1. Print the cameras, the probed videos, the common window and each camera's injected offset.
2. Print the blank filler frames in each window, and how far undistortion moves points.
3. Figure: each camera's motion signal on its own clock, and again corrected by the injected offset.
   If the loader is right, the corrected traces line up.

Output: results/data/.

Usage (from the repo folder):
    python temporal/scripts/checks/plot_data.py
"""
import os
import sys

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.checks.check_data import DATA_DURATION  # noqa: E402
from temporal.scripts.helpers.figures import plot_alignment  # noqa: E402
from temporal.scripts.helpers.reports import (  # noqa: E402
    report_blanks, report_cameras, report_checks, report_offsets, report_undistortion, report_videos)
from temporal.scripts.helpers.run_config import (  # noqa: E402
    CAMS, WINDOW_START, cached_motion, report_to_file, results_path, setup_run)


#========================================#
# CONFIG
#========================================#

NAME = "data"               # results folder






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Load the checkpoints, print the load reports, and save the alignment figure."""
    with report_to_file(NAME):
        setup = setup_run(DATA_DURATION)
        signals = cached_motion(setup, CAMS, compute_missing=False)

        # Reports
        report_cameras(setup.cameras)
        report_videos(setup.infos)
        report_checks(setup.n_common, setup.fps)
        report_offsets(setup.injected, setup.windows, WINDOW_START, setup.fps)
        report_blanks(signals)
        report_undistortion(list(setup.cameras.values()), setup.infos)

        # Figure
        print("\nFigures:")
        plot_alignment(signals, setup.injected, results_path(NAME, "alignment.png"))


if __name__ == "__main__":
    main()
