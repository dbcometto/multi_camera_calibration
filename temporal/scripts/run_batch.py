"""Run Steps 0-4 on the whole window at once, saving every checkpoint (plot_batch.py reports and draws them).

1. Setup: cameras, probed videos, injected offsets, frame windows (Step 0).
2. Track SOLVED_CAMS (Step 1) and scan every pair of them over SCAN_DURATION (Step 3), cached per camera
   and per pair.
3. The motion signal over the scanned frames, for plot_batch's motion figure (cached per camera).

Step 4's solve takes 0.2 s, so plot_batch.py runs it on the cached scans (with this CONFIG, imported).

Usage (from the repo folder):
    python temporal/scripts/run_batch.py
"""
import os
import sys
import time

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.run_config import (  # noqa: E402
    cached_motion, cached_scans, in_camera_order, pairs_of, scan_range, setup_run)


#========================================#
# CONFIG
#========================================#

# The reference 00_00 must be included; run_config's CAMS for all 12 (41 pairs, ~4 min cold scan)
SOLVED_CAMS = ["00_00", "00_02", "00_13", "00_21", "00_24", "00_29"]   # 14 pairs within 90 deg, 21-87 deg apart
SCAN_DURATION = 10.0        # s of pair scan, from the largest tested offset into the window






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Track, scan and measure motion, each from its checkpoint where the CONFIG still matches."""
    run_start = time.time()
    setup = setup_run()
    cams = in_camera_order(SOLVED_CAMS)
    frames = scan_range(setup, SCAN_DURATION)
    pairs = pairs_of(setup, cams)
    cached_scans(setup, pairs, frames)
    cached_motion(setup, cams, frames)
    print(f"Tracked and scanned {len(cams)} cameras, {len(pairs)} pairs over {len(frames) / setup.fps:g} s "
          f"in {time.time() - run_start:.0f} s; run plot_batch.py for the report and figures")


if __name__ == "__main__":
    main()
