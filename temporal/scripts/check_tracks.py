"""Check Step 1: KLT tracks within each camera.

1. Load cameras and videos, run the checks on load, and inject offsets (as check_data.py).
2. Track every camera over the window, one process per camera (cached in temporal/cache).
3. Print per-camera track stats.
4. Figures: tracks drawn over one frame per camera; live tracks over time with
   blank frames marked, and the track-length distribution per camera.

Usage (from the repo folder):
    python temporal/scripts/check_tracks.py
    python temporal/scripts/check_tracks.py --downscale 2 --duration 10
    python temporal/scripts/check_tracks.py --no-cache
"""
import argparse
import os
import sys
import time

from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.analysis import overlay_frame, read_frame  # noqa: E402
from temporal.scripts.helpers.figures import plot_overlay, plot_stats  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    RESULTS_DIR, add_track_arguments, report_to_file, track_run)


#========================================#
# CONFIG
#========================================#

# NOTE: cameras, offsets, the window and the figure settings are shared (helpers/)
OVERLAY_FIGURE_NAME = "check_tracks_overlay.png"
STATS_FIGURE_NAME = "check_tracks_stats.png"
REPORT_NAME = "check_tracks.txt"    # copy of everything printed






#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from run_config or the tracker."""
    parser = argparse.ArgumentParser()
    add_track_arguments(parser)
    return parser.parse_args()


def main() -> None:
    """Run the check, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, REPORT_NAME)
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def run(args: argparse.Namespace) -> None:
    """Track every camera, report the tracks, and save both figures."""
    run_start = time.time()
    setup, settings, tracks = track_run(args)

    # Figures
    print("\nFigures:")
    shown_k = {cam: overlay_frame(tracks[cam], setup.windows[cam]) for cam in args.cams}
    frames = {cam: read_frame(setup.paths[cam], setup.windows[cam], shown_k[cam])
              for cam in tqdm(args.cams, desc="Reading overlay frames", unit=" cam", leave=False)}
    plot_overlay(frames, shown_k, tracks, os.path.join(RESULTS_DIR, OVERLAY_FIGURE_NAME))
    plot_stats(tracks, setup.windows, settings, os.path.join(RESULTS_DIR, STATS_FIGURE_NAME))
    print(f"\nDone in {time.time() - run_start:.0f} s")


if __name__ == "__main__":
    main()
