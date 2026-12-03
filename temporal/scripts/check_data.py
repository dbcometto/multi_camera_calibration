"""Check the temporal data loader and show the injected offsets.

1. Load camera parameters.
2. Probe every video and run the checks on load (fps, size, timestamps, counts).
3. Draw random offsets and decode each camera's time window.
4. Plot a per-camera motion signal on each camera's own clock, and again
   corrected by the injected offset. If the loader is right, the corrected
   traces line up.

Usage (from the repo folder):
    python temporal/scripts/check_data.py
    python temporal/scripts/check_data.py --std 0.3 --seed 1 --duration 20
"""
import argparse
import os
import sys
import time

from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.analysis import cached_motion_energy  # noqa: E402
from temporal.scripts.helpers.figures import plot_alignment  # noqa: E402
from temporal.scripts.helpers.reports import report_blanks, report_undistortion  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    RESULTS_DIR, add_run_arguments, report_to_file, setup_run)


#========================================#
# CONFIG
#========================================#

# NOTE: cameras, offsets, the window start and the figure settings are shared (helpers/)
DURATION = 10.0             # s
FIGURE_NAME = "check_data.png"
REPORT_NAME = "check_data.txt"      # copy of everything printed






#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from CONFIG or run_config."""
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    parser.add_argument("--duration", type=float, default=DURATION, help="window length (s)")
    return parser.parse_args()


def main() -> None:
    """Run the check, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, REPORT_NAME)
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def run(args: argparse.Namespace) -> None:
    """Run the load checks, inject offsets, and save the alignment figure."""
    run_start = time.time()
    setup = setup_run(args)

    # Motion signal (cached) and figure
    print("\nDecoding windows for the motion signal (cached in temporal/cache)...")
    signals = {cam: cached_motion_energy(args.seq, cam, setup.paths[cam], setup.windows[cam])
               for cam in tqdm(args.cams, desc="Decoding windows", unit=" cam", leave=False)}
    report_blanks(signals)
    plot_alignment(signals, setup.injected, os.path.join(RESULTS_DIR, FIGURE_NAME))

    report_undistortion(list(setup.cameras.values()), setup.infos)
    print(f"\nDone in {time.time() - run_start:.0f} s")


if __name__ == "__main__":
    main()
