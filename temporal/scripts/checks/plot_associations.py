"""Report and draw check_associations.py's result: each camera pair's time offset from epipolar geometry alone.

1. Print each pair's peak against the injected offset (truth used for evaluation only), with the peak's
   strength, the runner-up, the moving-track counts, and the associations at the peak (associations_at,
   ~0.3 s per pair, from the cached tracks).
2. Print the grid mismatch test: the odd-offset pairs on the 1-frame grid and on even offsets only.
3. Figure: every pair's votes against the offset, with the truth and the peak.

Output: results/associations/.

Usage (from the repo folder):
    python temporal/scripts/checks/plot_associations.py
"""
import os
import sys

from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.helpers.analysis import GRID_TEST_STEP, N_GRID_TEST_PAIRS, grid_test_pairs  # noqa: E402
from temporal.scripts.helpers.figures import plot_vote_curves  # noqa: E402
from temporal.scripts.helpers.reports import report_grid_test, report_scan  # noqa: E402
from temporal.scripts.checks.check_associations import SCAN_CAMS, SCAN_DURATION  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    MAX_OFFSET, cached_scans, cached_tracks, in_camera_order, pairs_of, report_to_file, results_path,
    scan_range, setup_run)
from temporal.timing_pipeline.step3_association.association import associations_at  # noqa: E402
from temporal.timing_pipeline.step3_association.geometry import fundamental_matrix  # noqa: E402


#========================================#
# CONFIG
#========================================#

NAME = "associations"       # results folder






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Load the scans and tracks, report the pairs and the grid test, and save the vote-curve figure."""
    with report_to_file(NAME):
        setup = setup_run()
        cams = in_camera_order(SCAN_CAMS)
        frames = scan_range(setup, SCAN_DURATION)
        pairs = pairs_of(setup, cams)
        results = cached_scans(setup, pairs, frames, compute_missing=False)
        tracks = cached_tracks(setup, cams, compute_missing=False)

        # Associations at each pair's own peak (Step 4 calls the same at its solved offsets)
        n_associations = {}
        for cam_i, cam_j in tqdm(pairs, desc="Associations at the peaks", unit=" pair", leave=False):
            fundamental = fundamental_matrix(setup.cameras[cam_i], setup.cameras[cam_j])
            n_associations[(cam_i, cam_j)] = len(associations_at(
                tracks[cam_i], tracks[cam_j], fundamental, frames, MAX_OFFSET,
                results[(cam_i, cam_j)].peak_frames).track_i)
        report_scan(results, n_associations, setup.injected, setup.cameras)

        # Grid mismatch test
        test_pairs = grid_test_pairs(pairs, setup.injected, N_GRID_TEST_PAIRS)
        runs = {"1-frame grid": {pair: results[pair] for pair in test_pairs}}
        for label, speed_allowance in (("even, speed allowance", True), ("even, no allowance", False)):
            runs[label] = cached_scans(setup, test_pairs, frames, GRID_TEST_STEP, speed_allowance,
                                       compute_missing=False)
        report_grid_test(runs, setup.injected)

        # Figure
        print("\nFigures:")
        plot_vote_curves(results, setup.injected, results_path(NAME, "curves.png"))


if __name__ == "__main__":
    main()
