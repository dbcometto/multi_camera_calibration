"""Report and draw check_tracks.py's result: KLT tracks within each camera.

1. Print per-camera track stats.
2. Figures: tracks drawn over one frame per camera (decoded here, ~1 s per camera); live tracks over time
   with blank frames marked, and the track-length distribution per camera.

Output: results/tracks/.

Usage (from the repo folder):
    python temporal/scripts/checks/plot_tracks.py
"""
import os
import sys

from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.helpers.analysis import overlay_frame, read_frame  # noqa: E402
from temporal.scripts.helpers.figures import plot_overlay, plot_stats  # noqa: E402
from temporal.scripts.helpers.reports import report_tracks  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    CAMS, cached_tracks, report_to_file, results_path, setup_run)


#========================================#
# CONFIG
#========================================#

NAME = "tracks"             # results folder






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Load the tracks, report them, and save both figures."""
    with report_to_file(NAME):
        setup = setup_run()
        tracks = cached_tracks(setup, CAMS, compute_missing=False)
        report_tracks(tracks)

        # Figures
        print("\nFigures:")
        shown_k = {cam: overlay_frame(tracks[cam], setup.windows[cam]) for cam in CAMS}
        frames = {cam: read_frame(setup.paths[cam], setup.windows[cam], shown_k[cam])
                  for cam in tqdm(CAMS, desc="Reading overlay frames", unit=" cam", leave=False)}
        plot_overlay(frames, shown_k, tracks, results_path(NAME, "overlay.png"))
        plot_stats(tracks, setup.windows, results_path(NAME, "stats.png"))


if __name__ == "__main__":
    main()
