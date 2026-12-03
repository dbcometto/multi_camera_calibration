"""ARCHIVED (frozen, not maintained): the appearance-only Step 3 sweep (notes #8).

Tune Step 3 on a fast subset: recall against candidate count, one lever at a time.

1. Load, inject offsets and track every camera, as check_tracks.py (tracks come from its cache).
2. Cut TUNE_CAMS' tracks to the first TUNE_DURATION of the window, and fit their splines.
3. Ceiling: a geometry-only oracle per camera pair (cached), with checks for accidental passes.
4. Each run in RUNS: describe (cached per description setting), associate, and judge against
   the injected offsets (truth used for evaluation only).
5. Print the ceiling and a sweep table marking the Pareto front of recall against candidates.

Caveats: settings are tuned and judged on one sequence, so they may fit this data; one lever
at a time misses interactions (CLAHE and the contrast threshold both add keypoints).

Usage (from the repo folder):
    python temporal/scripts/_archive_step3_sift/tune_associations.py
"""
import argparse
import os
import sys
import time

import numpy as np
from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts._archive_step3_sift.helpers_sift import (  # noqa: E402
    PairEvaluation, cached_oracle, candidates_per_track, evaluate_pairs, report_ceiling, report_sweep,
    summarise_run, tuning_descriptor_dir)
from temporal.scripts.helpers.analysis import pair_offset  # noqa: E402
from temporal.scripts.helpers.run_config import (  # noqa: E402
    RESULTS_DIR, RunSetup, add_track_arguments, report_to_file, track_run)
from temporal.timing_pipeline._archive_step3_sift.association import (  # noqa: E402
    PAIR_OFFSET_SPAN, associate_cameras)
from temporal.timing_pipeline._archive_step3_sift.descriptors import (  # noqa: E402
    DescriptorSettings, describe_cameras)
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, TrackSettings, tracks_in_frames  # noqa: E402
from temporal.timing_pipeline.step2_splines.splines import Splines, fit_cameras  # noqa: E402
from temporal.timing_pipeline.step3_association.geometry import (  # noqa: E402
    camera_pairs, fundamental_matrix, moving_track_ids)


#========================================#
# CONFIG
#========================================#

# NOTE: the reference camera, offsets and window come from run_config, as in every script
TUNE_CAMS = ["00_00", "00_02", "00_13", "00_21", "00_24", "00_29"]     # 14 pairs within 90 deg (00_02-00_29 is over), 21-87 deg apart
TUNE_DURATION = 10.0        # s from the window start

# One lever at a time from the defaults: (name, DescriptorSettings changes, associate_cameras changes)
# NOTE: after a first sweep, add runs combining the best values here and run again
RUNS = [
    ("baseline", {}, {}),
    ("attach radius 2", dict(attach_radius=2.0), {}),
    ("attach radius 3", dict(attach_radius=3.0), {}),
    ("contrast 0.02", dict(contrast_threshold=0.02), {}),
    ("contrast 0.01", dict(contrast_threshold=0.01), {}),
    ("CLAHE clip 2", dict(clahe_clip=2.0), {}),
    ("ratio 0.8", {}, dict(ratio=0.8)),
    ("ratio 0.95", {}, dict(ratio=0.95)),
    ("time gap 2 s", {}, dict(max_time_gap=2.0)),
    ("time gap 1 s", {}, dict(max_time_gap=1.0)),
]
REPORT_NAME = "tune_associations.txt"   # copy of everything printed






#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from run_config or the tracker."""
    parser = argparse.ArgumentParser()
    add_track_arguments(parser)
    return parser.parse_args()


def main() -> None:
    """Run the sweep, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, REPORT_NAME)
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def run(args: argparse.Namespace) -> None:
    """Track (cached), cut the subset, compute the ceiling, run every setting, and report."""
    run_start = time.time()
    setup, track_settings, tracks = track_run(args)

    # Subset: TUNE_CAMS over the first TUNE_DURATION; camera j's splines need a margin of the largest offset
    cams = [cam for cam in args.cams if cam in TUNE_CAMS]         # the run's order, reference first
    n_frames = int(round(TUNE_DURATION * setup.fps))
    margin = int(np.ceil(PAIR_OFFSET_SPAN * args.max_offset * setup.fps))          # frames
    windows = {cam: dict(setup.windows[cam], n=n_frames) for cam in cams}
    tracks_window = {cam: tracks_in_frames(tracks[cam], windows[cam]["skip"], windows[cam]["skip"] + n_frames - 1)
                     for cam in cams}
    tracks_margin = {cam: tracks_in_frames(tracks[cam], windows[cam]["skip"] - margin,
                                           windows[cam]["skip"] + n_frames - 1 + margin) for cam in cams}
    splines = fit_cameras(tracks_margin)
    print(f"\nSubset: {len(cams)} cameras, {TUNE_DURATION:g} s ({n_frames} frames) from the window start")

    # Ceiling
    oracle, per_track = ceiling(args, setup, track_settings, windows, tracks_window, tracks_margin, splines)

    # One run per setting
    summaries, baseline = [], None
    for index, (name, description_changes, association_changes) in enumerate(RUNS):
        print(f"\nRun {index + 1}/{len(RUNS)}: {name}")
        settings = DescriptorSettings(**description_changes)
        descriptors, _ = describe_cameras(args.seq, {cam: setup.paths[cam] for cam in cams}, tracks_window,
                                          windows, track_settings, settings,
                                          cache_dir=tuning_descriptor_dir(settings))
        candidates = associate_cameras(setup.cameras, descriptors, args.max_offset, **association_changes)
        evaluations = evaluate_pairs(candidates, tracks_window, splines, setup.cameras, setup.injected,
                                     f"Judging {name}")
        summaries.append(summarise_run(name, tracks_window, descriptors, evaluations))
        baseline = evaluations if baseline is None else baseline

    report_ceiling(oracle, baseline, per_track, setup.cameras)
    report_sweep(summaries)
    print(f"\nDone in {time.time() - run_start:.0f} s")


def ceiling(args: argparse.Namespace, setup: RunSetup, track_settings: TrackSettings,
            windows: dict[str, dict[str, int]], tracks_window: dict[str, Tracks], tracks_margin: dict[str, Tracks],
            splines: dict[str, Splines]
            ) -> tuple[dict[tuple[str, str], PairEvaluation], dict[tuple[str, str], tuple[float, float]]]:
    """Geometry-only oracle for every pair, judged like the runs -> (evaluations, candidates per moving track)."""
    pairs = camera_pairs({cam: setup.cameras[cam] for cam in tracks_window})
    candidates, moving = {}, {}
    for cam_i, cam_j in tqdm(pairs, desc="Oracle", unit=" pair", leave=False):
        if cam_i not in moving:
            moving[cam_i] = moving_track_ids(tracks_window[cam_i])
        # TODO: nearest frame only while injected offsets are whole frames
        offset_frames = int(round(pair_offset(setup.injected, cam_i, cam_j) * setup.fps))
        frames = range(windows[cam_i]["skip"], windows[cam_i]["skip"] + windows[cam_i]["n"])
        # Camera j with the margin: its simultaneous frames can fall outside its own sub-window
        candidates[(cam_i, cam_j)] = cached_oracle(
            args.seq, tracks_window[cam_i], tracks_margin[cam_j], moving[cam_i],
            fundamental_matrix(setup.cameras[cam_i], setup.cameras[cam_j]), offset_frames, frames,
            track_settings)

    # Judged like the runs; camera j's moving tracks come from its sub-window, as for the runs
    evaluations = evaluate_pairs(candidates, tracks_window, splines, setup.cameras, setup.injected,
                                 "Judging oracle")
    per_track = {pair: candidates_per_track(evaluation, moving[pair[0]])
                 for pair, evaluation in evaluations.items()}
    return evaluations, per_track


if __name__ == "__main__":
    main()
