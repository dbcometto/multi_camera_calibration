"""Check Step 2: fit a least-squares cubic B-spline to every track (cached per camera; plot_splines.py reports them).

Usage (from the repo folder):
    python temporal/scripts/checks/check_splines.py
"""
import os
import sys
import time

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.helpers.run_config import CAMS, cached_splines, setup_run  # noqa: E402






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Fit every camera's splines (tracks from the cache, or tracked), from its checkpoint where the CONFIG matches."""
    run_start = time.time()
    setup = setup_run()
    cached_splines(setup, CAMS)
    print(f"Fitted splines for {len(CAMS)} cameras in {time.time() - run_start:.0f} s; run plot_splines.py")


if __name__ == "__main__":
    main()
