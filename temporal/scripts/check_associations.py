"""Check Step 3: each camera pair's time offset and track associations, from epipolar geometry alone.

1. Load, inject offsets and track every camera, as check_tracks.py (tracks come from its cache).
2. Scan every pair of CHECK_CAMS within the angle cap over CHECK_DURATION, starting the largest
   tested offset into the window (scan_frames), cached per pair: votes at every tested offset
   and the peak; then the associations at each peak (associations_at).
3. Report each pair's peak against the injected offset (truth used for evaluation only),
   with the peak's strength, the runner-up and the moving-track counts.
4. Grid mismatch test: a few pairs whose true offset is an odd number of frames, scanned on
   even offsets only, with the speed allowance on and off. A stand-in for real sub-frame
   offsets, which the loader cannot inject yet.
5. Figure: every pair's votes against the offset, with the truth and the peak.

Usage (from the repo folder):
    python temporal/scripts/check_associations.py
    python temporal/scripts/check_associations.py --all-pairs
    python temporal/scripts/check_associations.py --no-association-cache
"""
import argparse
import os
import sys
import time
from dataclasses import replace

from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.analysis import grid_test_pairs  # noqa: E402
from temporal.scripts.helpers.figures import plot_vote_curves  # noqa: E402
from temporal.scripts.helpers.reports import report_grid_test, report_scan  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    RESULTS_DIR, RunSetup, add_track_arguments, report_to_file, track_run)
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, TrackSettings  # noqa: E402
from temporal.timing_pipeline.step3_association.association import (  # noqa: E402
    AssociationSettings, PairOffset, associate_cameras, associations_at, cached_scan_pair, scan_frames)
from temporal.timing_pipeline.step3_association.geometry import MAX_PAIR_ANGLE, fundamental_matrix  # noqa: E402


#========================================#
# CONFIG
#========================================#

# NOTE: the reference camera, offsets and window come from run_config, as in every script
CHECK_CAMS = ["00_00", "00_02", "00_13", "00_21", "00_24", "00_29"]    # 14 pairs within 90 deg, 21-87 deg apart
CHECK_DURATION = 10.0           # s from the window start
CHECK_FRAME_STRIDE = 2          # frames of i between evaluated frames; ~17 s per pair (30 s at 1) on a 4-core laptop
                                # NOTE: on 00_00-00_24, stride 1 found the true offset and stride 2 was 1 frame off
N_GRID_TEST_PAIRS = 3           # pairs with an odd true offset, scanned again on even offsets only
GRID_TEST_STEP = 2              # frames; puts an odd truth a full frame from the nearest grid point
CURVES_FIGURE_NAME = "check_associations_curves.png"
REPORT_NAME = "check_associations.txt"      # copy of everything printed







#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from run_config, the tracker or the association."""
    parser = argparse.ArgumentParser()
    add_track_arguments(parser)
    parser.add_argument("--all-pairs", action="store_true",
                        help=f"scan every pair, not only those within {MAX_PAIR_ANGLE:g} deg")
    parser.add_argument("--no-association-cache", action="store_true",
                        help="scan again and overwrite the association cache")
    return parser.parse_args()


def main() -> None:
    """Run the check, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, REPORT_NAME)
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def run(args: argparse.Namespace) -> None:
    """Track (cached), scan every pair (cached), report against the truth, run the grid test, and save the figure."""
    run_start = time.time()
    setup, track_settings, tracks = track_run(args)

    # Subset: CHECK_CAMS over CHECK_DURATION, starting the largest offset into the window (the
    # window starts at the same local frame for every camera)
    settings = AssociationSettings(frame_stride=CHECK_FRAME_STRIDE)
    cams = [cam for cam in args.cams if cam in CHECK_CAMS]         # the run's order, reference first
    frames = scan_frames(setup.windows[cams[0]], args.max_offset, setup.fps, settings,
                         int(round(CHECK_DURATION * setup.fps)))
    print(f"\nSubset: {len(cams)} cameras, {len(frames) / setup.fps:g} s ({len(frames)} frames) from local "
          f"frame {frames.start} ({frames.start - setup.windows[cams[0]]['skip']} frames into the window)")

    # Scan every pair
    step_start = time.time()
    results, from_cache = associate_cameras(
        args.seq, setup.cameras, {cam: tracks[cam] for cam in cams}, setup.windows, frames, args.max_offset,
        track_settings, None if args.all_pairs else MAX_PAIR_ANGLE, settings,
        use_cache=not args.no_association_cache)
    print(f"\nScanned {len(results)} camera pairs in {time.time() - step_start:.0f} s")

    # Associations at each pair's own peak (Step 4 calls the same at its solved offsets)
    n_associations = {}
    for cam_i, cam_j in tqdm(results, desc="Associations at the peaks", unit=" pair", leave=False):
        n_associations[(cam_i, cam_j)] = len(associations_at(
            tracks[cam_i], tracks[cam_j], fundamental_matrix(setup.cameras[cam_i], setup.cameras[cam_j]),
            frames, args.max_offset, results[(cam_i, cam_j)].peak_frames, settings).track_i)
    report_scan(results, from_cache, n_associations, setup.injected, setup.cameras, settings)

    # Grid mismatch test
    step_start = time.time()
    runs = grid_test(args, setup, track_settings, tracks, frames, results, settings)
    print(f"\nGrid mismatch test in {time.time() - step_start:.0f} s")
    report_grid_test(runs, setup.injected)

    # Figure
    print("\nFigures:")
    plot_vote_curves(results, setup.injected, setup.cameras, settings, os.path.join(RESULTS_DIR, CURVES_FIGURE_NAME))
    print(f"\nDone in {time.time() - run_start:.0f} s")


def grid_test(args: argparse.Namespace, setup: RunSetup, track_settings: TrackSettings, tracks: dict[str, Tracks],
              frames: range, results: dict[tuple[str, str], PairOffset], settings: AssociationSettings
              ) -> dict[str, dict[tuple[str, str], PairOffset]]:
    """Scan pairs with an odd true offset on even offsets only, allowance on and off -> {label: {pair: PairOffset}}."""
    pairs = grid_test_pairs(list(results), setup.injected, N_GRID_TEST_PAIRS)
    variants = {"even, speed allowance": replace(settings, grid_step=GRID_TEST_STEP, speed_allowance=True),
                "even, no allowance": replace(settings, grid_step=GRID_TEST_STEP, speed_allowance=False)}
    runs = {"1-frame grid": {pair: results[pair] for pair in pairs}}
    for label, variant in variants.items():
        runs[label] = {(cam_i, cam_j): cached_scan_pair(
            args.seq, tracks[cam_i], tracks[cam_j], fundamental_matrix(setup.cameras[cam_i], setup.cameras[cam_j]),
            (setup.windows[cam_i], setup.windows[cam_j]), frames, args.max_offset, track_settings, variant,
            use_cache=not args.no_association_cache)[0] for cam_i, cam_j in pairs}
    return runs


if __name__ == "__main__":
    main()
