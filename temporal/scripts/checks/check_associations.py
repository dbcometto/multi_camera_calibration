"""Check Step 3: scan every pair of SCAN_CAMS, plus the grid mismatch test (cached; plot_associations.py reports).

1. Scan every pair of SCAN_CAMS within MAX_PAIR_ANGLE over SCAN_DURATION (the scans are shared with
   run_batch.py's checkpoints whenever the two scripts' cameras and durations agree).
2. Grid mismatch test: a few pairs whose true offset is an odd number of frames, scanned again on even
   offsets only, with the speed allowance on and off. A stand-in for real sub-frame offsets, which the
   loader cannot inject yet.

plot_associations.py imports this CONFIG.

Usage (from the repo folder):
    python temporal/scripts/checks/check_associations.py
"""
import os
import sys
import time

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.helpers.analysis import GRID_TEST_STEP, N_GRID_TEST_PAIRS, grid_test_pairs  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    cached_scans, in_camera_order, pairs_of, scan_range, setup_run)


#========================================#
# CONFIG
#========================================#

SCAN_CAMS = ["00_00", "00_02", "00_13", "00_21", "00_24", "00_29"]     # 14 pairs within 90 deg, 21-87 deg apart
SCAN_DURATION = 10.0        # s of pair scan, from the largest tested offset into the window






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Scan the pairs and the grid-test variants, each from its checkpoint where the CONFIG still matches."""
    run_start = time.time()
    setup = setup_run()
    frames = scan_range(setup, SCAN_DURATION)
    pairs = pairs_of(setup, in_camera_order(SCAN_CAMS))
    cached_scans(setup, pairs, frames)

    # Grid mismatch test: even offsets only, with the speed allowance on and off
    test_pairs = grid_test_pairs(pairs, setup.injected, N_GRID_TEST_PAIRS)
    for speed_allowance in (True, False):
        cached_scans(setup, test_pairs, frames, GRID_TEST_STEP, speed_allowance)
    print(f"Scanned {len(pairs)} pairs and {len(test_pairs)} grid-test pairs in {time.time() - run_start:.0f} s; "
          "run plot_associations.py")


if __name__ == "__main__":
    main()
