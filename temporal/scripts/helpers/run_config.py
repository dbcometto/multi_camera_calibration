"""Run settings, arguments and setup shared by the temporal scripts, so every script sees the same run."""
import argparse
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from typing import TextIO

from temporal.scripts.helpers.reports import (
    probe_videos, report_cameras, report_checks, report_offsets, report_tracks)
from temporal.timing_pipeline.step0_data.loader import (
    SEQ, Camera, VideoInfo, check_videos, draw_offsets, frame_windows, video_path)
from temporal.timing_pipeline.step1_tracks.tracker import (
    DOWNSCALE, Tracks, TrackSettings, track_cameras)
from temporal.timing_pipeline.step3_association.association import (
    AssociationSettings, PairOffset, associate_cameras, scan_frames)
from temporal.timing_pipeline.step3_association.geometry import MAX_PAIR_ANGLE


#========================================#
# CONFIG
#========================================#

CAMS = ["00_00", "00_01", "00_02", "00_03", "00_04", "00_07",
        "00_13", "00_18", "00_21", "00_24", "00_28", "00_29"]   # the first is the reference (s = 0)
OFFSET_STD = 0.5            # s
SEED = 20250530
MAX_OFFSET = 1.0            # s; hard bound on |s|
WINDOW_START = None         # s of local time; None = MAX_OFFSET, so every camera fits
TRACK_DURATION = None       # s of tracked window; None = the whole common window
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")

# Pair scans (Steps 3-4): a subset of cameras over a stretch of the window
SCAN_CAMS = ["00_00", "00_02", "00_13", "00_21", "00_24", "00_29"]     # 14 pairs within 90 deg, 21-87 deg apart
SCAN_DURATION = 10.0        # s from the scan start
SCAN_FRAME_STRIDE = 2       # frames of i between evaluated frames; ~17 s per pair (30 s at 1) on a 4-core laptop
                            # NOTE: on 00_00-00_24, stride 1 found the true offset and stride 2 was 1 frame off






#========================================#
# ARGUMENTS
#========================================#

def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared run options to a script's parser; every default comes from CONFIG."""
    parser.add_argument("--seq", default=SEQ)
    parser.add_argument("--cams", nargs="+", default=CAMS, help="first camera is the reference")
    parser.add_argument("--std", type=float, default=OFFSET_STD, help="offset std (s)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-offset", type=float, default=MAX_OFFSET, help="largest |offset| (s)")
    parser.add_argument("--start", type=float, default=WINDOW_START,
                        help="window start, local time (s); default = --max-offset so every camera fits")


def add_track_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the run options and the tracking options, for the scripts that use tracks."""
    add_run_arguments(parser)
    parser.add_argument("--duration", type=float, default=TRACK_DURATION,
                        help="window length (s); default = the whole common window")
    parser.add_argument("--downscale", type=int, default=DOWNSCALE,
                        help="integer factor frames shrink by before tracking")
    parser.add_argument("--no-cache", action="store_true", help="track again and overwrite the cache")


def add_scan_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the run, tracking and pair-scan options, for the scripts that scan camera pairs."""
    add_track_arguments(parser)
    parser.add_argument("--all-pairs", action="store_true",
                        help=f"scan every pair, not only those within {MAX_PAIR_ANGLE:g} deg")
    parser.add_argument("--no-association-cache", action="store_true",
                        help="scan again and overwrite the association cache")


def window_start(args: argparse.Namespace) -> float:
    """The window's start in local time (s): --start, or --max-offset so every camera fits."""
    return args.max_offset if args.start is None else args.start






#========================================#
# SETUP
#========================================#

@dataclass
class RunSetup:
    """Everything a script needs about the run's cameras, videos, offsets and frame windows."""
    cameras: dict[str, Camera]
    paths: dict[str, str]
    infos: dict[str, VideoInfo]
    fps: float                                  # frames/s
    injected: dict                              # from draw_offsets
    windows: dict[str, dict[str, int]]          # {cam: dict(start, skip, n)} for iter_frames


def setup_run(args: argparse.Namespace) -> RunSetup:
    """Load cameras, probe and check the videos, inject offsets and pick windows, reporting each."""
    start_time = window_start(args)     # s

    # Cameras and videos
    cameras = report_cameras(args.seq, args.cams)
    paths = {cam: video_path(args.seq, cam) for cam in args.cams}
    infos = probe_videos(paths)
    n_common = check_videos(infos)
    fps = infos[args.cams[0]].fps
    report_checks(n_common, fps)

    # Offsets and the frames each camera reads
    injected = draw_offsets(args.cams, fps, args.std, args.seed, args.max_offset)
    windows = frame_windows(injected, n_common, start_time, args.duration)
    report_offsets(injected, windows, start_time, windows[args.cams[0]]["n"] / fps)
    return RunSetup(cameras, paths, infos, fps, injected, windows)


def track_run(args: argparse.Namespace) -> tuple[RunSetup, TrackSettings, dict[str, Tracks]]:
    """Set up the run and track every camera (cached), reporting each step -> (setup, settings, tracks)."""
    setup = setup_run(args)
    print("\nTracking (one process per camera; cached in temporal/cache)...")
    settings = TrackSettings(downscale=args.downscale)
    tracks, from_cache = track_cameras(args.seq, setup.paths, setup.cameras, setup.windows,
                                       setup.fps, settings, use_cache=not args.no_cache)
    report_tracks(tracks, from_cache, settings)
    return setup, settings, tracks


def scan_run(args: argparse.Namespace, setup: RunSetup, track_settings: TrackSettings, tracks: dict[str, Tracks],
             cams: list[str]) -> tuple[range, AssociationSettings, dict[tuple[str, str], PairOffset],
                                       dict[tuple[str, str], bool]]:
    """Scan every pair of cams (cached) over SCAN_DURATION, reporting each step -> (frames, settings, results, from_cache).

    cams: in the run's order, reference first. The scan starts the largest tested offset into the
    window (scan_frames); the window starts at the same local frame for every camera.
    """
    settings = AssociationSettings(frame_stride=SCAN_FRAME_STRIDE)
    frames = scan_frames(setup.windows[cams[0]], args.max_offset, setup.fps, settings,
                         int(round(SCAN_DURATION * setup.fps)))
    print(f"\nSubset: {len(cams)} cameras, {len(frames) / setup.fps:g} s ({len(frames)} frames) from local "
          f"frame {frames.start} ({frames.start - setup.windows[cams[0]]['skip']} frames into the window)")

    step_start = time.time()
    results, from_cache = associate_cameras(
        args.seq, setup.cameras, {cam: tracks[cam] for cam in cams}, setup.windows, frames, args.max_offset,
        track_settings, None if args.all_pairs else MAX_PAIR_ANGLE, settings,
        use_cache=not args.no_association_cache)
    print(f"\nScanned {len(results)} camera pairs in {time.time() - step_start:.0f} s")
    return frames, settings, results, from_cache






#========================================#
# REPORT FILE
#========================================#

class _Tee:
    """A stream that writes to several streams at once."""

    def __init__(self, *streams: TextIO):
        """Keep the streams to write to."""
        self.streams = streams

    def write(self, text: str) -> None:
        """Write text to every stream."""
        for stream in self.streams:
            stream.write(text)

    def flush(self) -> None:
        """Flush every stream."""
        for stream in self.streams:
            stream.flush()


@contextmanager
def report_to_file(path: str) -> Iterator[None]:
    """Print to the terminal and to a text file at the same time (overwritten each run).

    Only stdout is copied: tqdm bars go to stderr, so they stay out of the file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file, redirect_stdout(_Tee(sys.stdout, file)):
        yield
