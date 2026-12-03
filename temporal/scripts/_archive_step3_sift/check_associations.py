"""ARCHIVED (frozen, not maintained): the appearance-only Step 3 check, replaced by scripts/check_associations.py.

NOTE: it still writes results/check_associations*.{txt,png}, over the new check's report.

Check Step 3: candidate track pairs across cameras, from SIFT keypoints attached to tracks.

1. Load, inject offsets and track every camera, as check_tracks.py (tracks come from its cache).
2. Attach SIFT keypoints to every camera's tracks (one process per camera; cached).
3. Match every camera pair within the angle cap, with the default settings.
4. Fit splines and judge each candidate against the injected offsets (truth used for
   evaluation only): recall of moving tracks, and the share of consistent candidates,
   which is only an upper bound on precision.
5. Figures: recall per pair against viewing angle; the closest pair's candidates drawn
   across its two frames, a random sample and the most-voted (the real check of precision).

Usage (from the repo folder):
    python temporal/scripts/_archive_step3_sift/check_associations.py
    python temporal/scripts/_archive_step3_sift/check_associations.py --max-pair-angle 60
    python temporal/scripts/_archive_step3_sift/check_associations.py --no-descriptor-cache
"""
import argparse
import os
import sys
import time

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts._archive_step3_sift.helpers_sift import (  # noqa: E402
    PairEvaluation, busiest_frame, evaluate_pairs, match_segments, plot_matches, plot_recall,
    report_candidates, report_descriptors, shown_matches)
from temporal.scripts.helpers.analysis import pair_offset, read_frame  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    RESULTS_DIR, RunSetup, add_track_arguments, report_to_file, track_run)
from temporal.timing_pipeline._archive_step3_sift.association import associate_cameras  # noqa: E402
from temporal.timing_pipeline._archive_step3_sift.descriptors import (  # noqa: E402
    DescriptorSettings, describe_cameras)
from temporal.timing_pipeline.step1_tracks.tracker import Tracks  # noqa: E402
from temporal.timing_pipeline.step2_splines.splines import fit_cameras  # noqa: E402
from temporal.timing_pipeline.step3_association.geometry import MAX_PAIR_ANGLE, viewing_angle  # noqa: E402


#========================================#
# CONFIG
#========================================#

# NOTE: cameras, offsets, the window and the figure settings are shared (helpers/)
SETTING_LABEL = "default"                   # the association settings reported (see tune_associations.py)
RECALL_FIGURE_NAME = "check_associations_recall.png"
MATCHES_FIGURE_NAME = "check_associations_matches.png"
REPORT_NAME = "check_associations.txt"      # copy of everything printed






#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from run_config, the tracker or the association."""
    parser = argparse.ArgumentParser()
    add_track_arguments(parser)
    parser.add_argument("--max-pair-angle", type=float, default=MAX_PAIR_ANGLE,
                        help="largest angle between two cameras' viewing directions (deg)")
    parser.add_argument("--no-descriptor-cache", action="store_true",
                        help="describe again and overwrite the descriptor cache")
    return parser.parse_args()


def main() -> None:
    """Run the check, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, REPORT_NAME)
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def run(args: argparse.Namespace) -> None:
    """Track (cached), describe (cached), associate every pair, judge against the truth, and save figures."""
    run_start = time.time()
    setup, track_settings, tracks = track_run(args)

    # Descriptors
    print("\nDescribing (one process per camera; cached in temporal/cache)...")
    step_start = time.time()
    settings = DescriptorSettings()
    descriptors, from_cache = describe_cameras(args.seq, setup.paths, tracks, setup.windows, track_settings,
                                               settings, use_cache=not args.no_descriptor_cache)
    print(f"  described in {time.time() - step_start:.0f} s")
    report_descriptors(tracks, descriptors, from_cache, settings)

    # Candidates
    step_start = time.time()
    candidates = associate_cameras(setup.cameras, descriptors, args.max_offset, args.max_pair_angle)
    print(f"\nAssociated {len(candidates)} camera pairs in {time.time() - step_start:.0f} s")

    # Judge against the injected offsets (evaluation only)
    step_start = time.time()
    splines = fit_cameras(tracks)
    evaluations = {SETTING_LABEL: evaluate_pairs(candidates, tracks, splines, setup.cameras, setup.injected,
                                                 "Judging")}
    print(f"\nFitted splines and judged the candidates in {time.time() - step_start:.0f} s")
    report_candidates(evaluations, setup.cameras)

    # Figures
    print("\nFigures:")
    plot_recall(evaluations, setup.cameras, os.path.join(RESULTS_DIR, RECALL_FIGURE_NAME))
    matches_figure(setup, tracks, evaluations[SETTING_LABEL])
    print(f"\nDone in {time.time() - run_start:.0f} s")


def matches_figure(setup: RunSetup, tracks: dict[str, Tracks],
                   evaluations: dict[tuple[str, str], PairEvaluation]) -> None:
    """Draw the closest camera pair's candidates at its busiest frame and the simultaneous frame in j."""
    cam_i, cam_j = min(evaluations, key=lambda pair: viewing_angle(setup.cameras[pair[0]],
                                                                   setup.cameras[pair[1]]))
    evaluation = evaluations[(cam_i, cam_j)]

    # TODO: nearest frame only while injected offsets are whole frames
    k_i = busiest_frame(evaluation.candidates, tracks[cam_i])
    k_j = k_i + int(round(pair_offset(setup.injected, cam_i, cam_j) * setup.fps))
    points_i, points_j, consistent, votes = match_segments(evaluation.candidates, evaluation.consistent,
                                                           tracks[cam_i], tracks[cam_j], k_i, k_j)
    sample, most_voted = shown_matches(votes)
    panels = [(name, points_i[rows], points_j[rows], consistent[rows])
              for name, rows in (("Random sample", sample), ("Most votes", most_voted))]
    frame_i = read_frame(setup.paths[cam_i], setup.windows[cam_i], k_i)
    frame_j = read_frame(setup.paths[cam_j], setup.windows[cam_j], k_j)
    plot_matches(frame_i, frame_j, (cam_i, cam_j), (k_i / setup.fps, k_j / setup.fps), panels, len(votes),
                 os.path.join(RESULTS_DIR, MATCHES_FIGURE_NAME))


if __name__ == "__main__":
    main()
