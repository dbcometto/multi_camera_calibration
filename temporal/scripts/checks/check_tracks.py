"""Check Step 1: track every camera over the whole window (cached per camera; plot_tracks.py reports them).

Usage (from the repo folder):
    python temporal/scripts/checks/check_tracks.py
"""
import os
import sys
import time

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.helpers.run_config import CAMS, cached_tracks, setup_run  # noqa: E402






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Track every camera, one process each, from its checkpoint where the CONFIG still matches."""
    run_start = time.time()
    setup = setup_run()
    cached_tracks(setup, CAMS)
    print(f"Tracked {len(CAMS)} cameras in {time.time() - run_start:.0f} s; run plot_tracks.py")


if __name__ == "__main__":
    main()
