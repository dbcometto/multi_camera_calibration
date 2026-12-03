"""Check Step 4: one clock offset per camera, solved from Step 3's pair offsets.

1. Load, inject offsets and track every camera, as check_tracks.py (tracks come from its cache).
2. Scan every pair of SCAN_CAMS (or every camera, with --all-cams) as check_associations.py
   (run_config.scan_run; the scans come from its cache).
3. Solve: a plain least-squares baseline on every pair's top peak, then solve_offsets
   (RANSAC over spanning trees, scored on the vote curves, then a weighted refit).
4. Report each camera's offset against the injected truth (used for evaluation only), how each
   pair fits the solution, and each pair's triangle closures (a diagnostic).
5. Figures: vote curves centred on the solution, score slices per camera, camera errors, the
   pair matrix, the recording spans in true time, and the motion signal (cached) corrected by
   the truth and by the estimate.

Usage (from the repo folder):
    python temporal/scripts/check_offsets.py
    python temporal/scripts/check_offsets.py --all-cams
"""
import argparse
import os
import sys
import time

from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.helpers.analysis import cached_motion_energy, triangle_closures  # noqa: E402
from temporal.scripts.helpers.figures import (  # noqa: E402
    plot_alignment, plot_offset_curves, plot_offset_errors, plot_pair_matrix, plot_score_slices, plot_timeline)
from temporal.scripts.helpers.reports import report_camera_offsets, report_pair_fits  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    RESULTS_DIR, SCAN_CAMS, add_scan_arguments, report_to_file, scan_run, track_run)
from temporal.timing_pipeline.step4_offsets.offsets import OffsetSettings, fit_offsets, solve_offsets  # noqa: E402


#========================================#
# CONFIG
#========================================#

# NOTE: the reference camera, offsets, window and scanned cameras come from run_config, as in every script
OUTPUT_NAME = "check_offsets"               # report and figure names start with this
ALL_CAMS_SUFFIX = "_all_cams"               # added with --all-cams
FIGURE_SUFFIXES = dict(curves="_curves", scores="_scores", errors="_errors", matrix="_matrix",
                       timeline="_timeline", motion="_motion")







#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from run_config, the tracker or the association."""
    parser = argparse.ArgumentParser()
    add_scan_arguments(parser)
    parser.add_argument("--all-cams", action="store_true",
                        help="solve every camera in --cams, not only run_config's SCAN_CAMS")
    return parser.parse_args()


def main() -> None:
    """Run the check, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, f"{output_stem(args)}.txt")
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def output_stem(args: argparse.Namespace) -> str:
    """Report and figure names without suffix or extension: separate files with --all-cams."""
    return OUTPUT_NAME + (ALL_CAMS_SUFFIX if args.all_cams else "")


def run(args: argparse.Namespace) -> None:
    """Track (cached), scan every pair (cached), solve the offsets, report against the truth, and save the figures."""
    run_start = time.time()
    setup, track_settings, tracks = track_run(args)

    # Scan every pair
    cams = args.cams if args.all_cams else [cam for cam in args.cams if cam in SCAN_CAMS]  # reference first
    frames, _, results, _ = scan_run(args, setup, track_settings, tracks, cams)

    # Solve: the plain baseline, then the robust solve
    settings = OffsetSettings()
    voted = {pair: result for pair, result in results.items() if result.strength > 0}   # as in solve_offsets
    baseline = fit_offsets(cams, {pair: float(result.peak_frames) for pair, result in voted.items()},
                           {pair: result.strength for pair, result in voted.items()})
    step_start = time.time()
    solution = solve_offsets(results, cams, settings)
    print(f"\nSolved {len(cams)} camera offsets from {len(results)} pairs in {time.time() - step_start:.1f} s "
          f"({settings.n_hypotheses} spanning trees)")

    # Reports
    report_camera_offsets(solution, baseline, setup.injected)
    report_pair_fits(solution, results, setup.injected, triangle_closures(results), settings)

    # Motion signal over the scanned frames (cached; the window starts at the same local frame for every camera)
    print("\nMotion signal over the scanned frames (cached in temporal/cache)...")
    signals = {cam: cached_motion_energy(args.seq, cam, setup.paths[cam],
                                         dict(start=setup.windows[cam]["start"], skip=frames.start, n=len(frames)))
               for cam in tqdm(cams, desc="Motion signal", unit=" cam", leave=False)}

    # Figures
    print("\nFigures:")
    paths = {name: os.path.join(RESULTS_DIR, f"{output_stem(args)}{suffix}.png")
             for name, suffix in FIGURE_SUFFIXES.items()}
    plot_offset_curves(results, solution, setup.injected, paths["curves"])
    plot_score_slices(results, solution, setup.injected, settings, paths["scores"])
    plot_offset_errors(solution, baseline, setup.injected, paths["errors"])
    plot_pair_matrix(results, solution, setup.injected, paths["matrix"])
    plot_timeline(solution, setup.injected, frames, paths["timeline"])
    plot_alignment(signals, setup.injected, paths["motion"], estimated=solution.offsets)
    print(f"\nDone in {time.time() - run_start:.0f} s")


if __name__ == "__main__":
    main()
