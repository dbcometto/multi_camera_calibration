"""Run settings shared by every script, and the run's stages with their checkpoints.

The shared settings (cameras, injected offsets, tracked window) are constants here, so every script sees
the same run; each run or check script picks its own cameras and durations in its CONFIG, and its plot
script imports them from it. Each stage (probes, tracks, pair scans, motion signal, splines, replay
history) loads its checkpoint when the CONFIG it was made with still matches, and computes it otherwise.
The plot scripts pass compute_missing=False, so they only load (and raise if the run or check script has
not been run).
"""
import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from typing import TextIO

from tqdm import tqdm

from temporal.scripts.helpers.analysis import MOTION_SCALE, ReplayHistory, motion_energy, replay_history
from temporal.scripts.helpers.checkpoints import (
    checkpoints, config_of, from_arrays, load_checkpoint, save_checkpoint, to_arrays)
from temporal.timing_pipeline.step0_data import loader
from temporal.timing_pipeline.step0_data.loader import (
    SEQ, Camera, VideoInfo, check_videos, draw_offsets, frame_windows, load_calibration, probe_video, video_path)
from temporal.timing_pipeline.step1_tracks import tracker
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, track_cameras
from temporal.timing_pipeline.step2_splines import splines
from temporal.timing_pipeline.step2_splines.splines import Splines, fit_cameras
from temporal.timing_pipeline.step3_association import association, geometry
from temporal.timing_pipeline.step3_association.association import (
    GRID_STEP, SPEED_ALLOWANCE, PairOffset, scan_frames, scan_pair)
from temporal.timing_pipeline.step3_association.geometry import camera_pairs, fundamental_matrix
from temporal.timing_pipeline.step4_offsets import offsets
from temporal.timing_pipeline.step5_replay import replay
from temporal.timing_pipeline.step5_replay.replay import replay_offsets


#========================================#
# CONFIG
#========================================#

#----------# RUN #----------#

CAMS = ["00_00", "00_01", "00_02", "00_03", "00_04", "00_07",
        "00_13", "00_18", "00_21", "00_24", "00_28", "00_29"]   # the first is the reference (s = 0)
OFFSET_STD = 0.5            # s
SEED = 20250530
MAX_OFFSET = 1.0            # s; hard bound on |s|
WINDOW_START = MAX_OFFSET   # s of local time; MAX_OFFSET, so every camera fits
TRACK_DURATION = None       # s of tracked window; None = the whole common window


#----------# OUTPUT #----------#

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results"))
REPORT_NAME = "report.txt"  # in each script's results folder






#========================================#
# SETUP (Step 0)
#========================================#

@dataclass
class RunSetup:
    """Everything a script needs about the run's cameras, videos, offsets and frame windows."""
    cameras: dict[str, Camera]
    paths: dict[str, str]
    infos: dict[str, VideoInfo]
    n_common: int                               # frames every camera can provide
    fps: float                                  # frames/s
    injected: dict                              # from draw_offsets (truth, for evaluation only)
    windows: dict[str, dict[str, int]]          # {cam: dict(start, skip, n)} for iter_frames


def cached_probes(paths: dict[str, str]) -> dict[str, VideoInfo]:
    """Every video's probe (frames counted by decoding, ~5 s per video), cached with the file's size and time."""
    infos = {}
    for cam, path in tqdm(paths.items(), desc="Probing videos", unit=" cam", leave=False):
        file_stat = os.stat(path)
        config = config_of(loader, video=os.path.basename(path), size=file_stat.st_size, mtime=file_stat.st_mtime)
        stored = load_checkpoint(f"probes/{cam}", config)
        if stored is None:
            stored = to_arrays(probe_video(path, progress=True))
            save_checkpoint(f"probes/{cam}", config, stored)
        infos[cam] = from_arrays(VideoInfo, stored)
    return infos


def setup_run(duration: float | None = TRACK_DURATION, seed: int = SEED) -> RunSetup:
    """Load the cameras, probe and check the videos, inject offsets (drawn with seed) and pick every camera's
    window (duration s)."""
    cameras = load_calibration(SEQ, CAMS)
    paths = {cam: video_path(SEQ, cam) for cam in CAMS}
    infos = cached_probes(paths)
    n_common = check_videos(infos)
    fps = infos[CAMS[0]].fps
    injected = draw_offsets(CAMS, fps, OFFSET_STD, seed, MAX_OFFSET)
    windows = frame_windows(injected, n_common, WINDOW_START, duration)
    return RunSetup(cameras, paths, infos, n_common, fps, injected, windows)


def in_camera_order(cams: list[str]) -> list[str]:
    """A script's cameras in CAMS order; the reference must be among them, as the solve holds its first at s = 0."""
    if CAMS[0] not in cams:
        raise ValueError(f"the reference camera {CAMS[0]} must be among {cams} (the truth is relative to it)")
    return [cam for cam in CAMS if cam in cams]


def pairs_of(setup: RunSetup, cams: list[str]) -> list[tuple[str, str]]:
    """The pairs of cams (in CAMS order) viewing within MAX_PAIR_ANGLE."""
    return camera_pairs({cam: setup.cameras[cam] for cam in cams})


def scan_range(setup: RunSetup, duration: float) -> range:
    """Camera i's scanned frames: duration s from the largest tested offset into the window (scan_frames)."""
    return scan_frames(setup.windows[CAMS[0]], MAX_OFFSET, setup.fps, int(round(duration * setup.fps)))






#========================================#
# CHECKPOINTS
#========================================#

#----------# TRACKS (Step 1) #----------#

def _tracks_config(setup: RunSetup, cam: str) -> dict:
    """What a camera's tracks depend on: the loader and tracker CONFIG, its video and its frame window."""
    return config_of(loader, tracker, video=os.path.basename(setup.paths[cam]), window=setup.windows[cam],
                     fps=setup.fps)


def cached_tracks(setup: RunSetup, cams: list[str], compute_missing: bool = True) -> dict[str, Tracks]:
    """Each camera's tracks over its window; the missing ones are tracked together (one process per camera)."""
    def track(missing: list[str]) -> dict[str, dict]:
        """Track the missing cameras, one process each."""
        tracked = track_cameras({cam: setup.paths[cam] for cam in missing}, setup.cameras, setup.windows, setup.fps)
        return {cam: to_arrays(tracks) for cam, tracks in tracked.items()}

    files = {cam: (f"tracks/{cam}", _tracks_config(setup, cam)) for cam in cams}
    stored = checkpoints(files, track if compute_missing else None)
    return {cam: from_arrays(Tracks, stored[cam]) for cam in cams}


#----------# PAIR SCANS (Step 3) #----------#

def _scan_config(setup: RunSetup, pair: tuple[str, str], frames: range, grid_step: int,
                 speed_allowance: bool) -> dict:
    """What a pair's scan depends on: both cameras' tracks, the geometry and association CONFIG, frames and grid."""
    return config_of(geometry, association, tracks=[_tracks_config(setup, cam) for cam in pair],
                     frames=[frames.start, frames.stop], max_offset=MAX_OFFSET, grid_step=grid_step,
                     speed_allowance=speed_allowance)


def cached_scans(setup: RunSetup, pairs: list[tuple[str, str]], frames: range, grid_step: int = GRID_STEP,
                 speed_allowance: bool = SPEED_ALLOWANCE, compute_missing: bool = True
                 ) -> dict[tuple[str, str], PairOffset]:
    """Each pair's scan over camera i's frames; the missing ones are scanned (~17 s per pair per 10 s)."""
    def scan(missing: list[tuple[str, str]]) -> dict[tuple[str, str], dict]:
        """Scan the missing pairs, with their cameras' tracks from the cache (or tracked)."""
        tracks = cached_tracks(setup, list(dict.fromkeys(cam for pair in missing for cam in pair)))
        scans = {}
        for cam_i, cam_j in tqdm(missing, desc="Scanning pairs", unit=" pair", leave=False):
            fundamental = fundamental_matrix(setup.cameras[cam_i], setup.cameras[cam_j])
            scans[(cam_i, cam_j)] = to_arrays(scan_pair(tracks[cam_i], tracks[cam_j], fundamental, frames, MAX_OFFSET,
                                                        grid_step, speed_allowance))
        return scans

    files = {pair: (f"scans/{pair[0]}_{pair[1]}", _scan_config(setup, pair, frames, grid_step, speed_allowance))
             for pair in pairs}
    stored = checkpoints(files, scan if compute_missing else None)
    return {pair: from_arrays(PairOffset, stored[pair]) for pair in pairs}


#----------# MOTION SIGNAL, SPLINES (checks) #----------#

def cached_motion(setup: RunSetup, cams: list[str], frames: range | None = None,
                  compute_missing: bool = True) -> dict[str, tuple]:
    """Each camera's motion signal (motion_energy, ~3 s per camera) over its window, or over local frames `frames`."""
    windows = {cam: setup.windows[cam] if frames is None
               else dict(start=setup.windows[cam]["start"], skip=frames.start, n=len(frames)) for cam in cams}

    def measure(missing: list[str]) -> dict[str, dict]:
        """Decode the missing cameras' windows for their motion signal."""
        signals = {}
        for cam in tqdm(missing, desc="Motion signal", unit=" cam", leave=False):
            times, energy, n_blank = motion_energy(setup.paths[cam], windows[cam])
            signals[cam] = dict(times=times, energy=energy, n_blank=n_blank)
        return signals

    files = {cam: (f"motion/{cam}", config_of(loader, video=os.path.basename(setup.paths[cam]), window=windows[cam],
                                              scale=MOTION_SCALE)) for cam in cams}
    stored = checkpoints(files, measure if compute_missing else None)
    return {cam: (stored[cam]["times"], stored[cam]["energy"], int(stored[cam]["n_blank"])) for cam in cams}


def cached_splines(setup: RunSetup, cams: list[str], compute_missing: bool = True) -> dict[str, Splines]:
    """Each camera's track splines (~3 s per camera), with its tracks from the cache (or tracked)."""
    def fit(missing: list[str]) -> dict[str, dict]:
        """Fit the missing cameras' splines."""
        return {cam: to_arrays(camera_splines) for cam, camera_splines in fit_cameras(cached_tracks(setup, missing)).items()}

    files = {cam: (f"splines/{cam}", config_of(splines, tracks=_tracks_config(setup, cam))) for cam in cams}
    stored = checkpoints(files, fit if compute_missing else None)
    return {cam: from_arrays(Splines, stored[cam]) for cam in cams}


#----------# REPLAY (Step 5) #----------#

def _replay_file(setup: RunSetup, cams: list[str]) -> tuple[str, dict]:
    """The replay history's checkpoint: what every estimate depends on (Steps 0-5's CONFIG, cameras, windows)."""
    return "replay/history", config_of(loader, tracker, geometry, association, offsets, replay, cams=cams,
                                       windows=[setup.windows[cam] for cam in cams], fps=setup.fps)


def save_replay_history(setup: RunSetup, history: ReplayHistory) -> None:
    """Save the replay's estimates so far (overwritten after each estimate, so a stopped run keeps its estimates)."""
    save_checkpoint(*_replay_file(setup, list(history.cams)), to_arrays(history))


def saved_replay_history(setup: RunSetup, cams: list[str]) -> ReplayHistory | None:
    """The replay history saved for these cameras and the current CONFIG, or None."""
    stored = load_checkpoint(*_replay_file(setup, cams))
    return None if stored is None else from_arrays(ReplayHistory, stored)


def load_replay_history(setup: RunSetup, cams: list[str]) -> ReplayHistory:
    """The replay history saved for these cameras and the current CONFIG (raises if there is none)."""
    history = saved_replay_history(setup, cams)
    if history is None:
        raise FileNotFoundError("no replay history with the current CONFIG: run the replay script first")
    return history


def replay_and_save(setup: RunSetup, cams: list[str],
                    after_estimate: Callable[[ReplayHistory], None] | None = None) -> ReplayHistory:
    """Replay the cameras (Step 5), saving the history after every estimate -> the last history.

    after_estimate(history) runs after each save (e.g. a live window); its time is not counted as work.
    """
    estimates, work_seconds, history = [], [], None
    step_start = time.time()
    for estimate in replay_offsets(setup.cameras, {cam: setup.paths[cam] for cam in cams}, setup.windows,
                                   setup.fps, MAX_OFFSET):
        work_seconds.append(time.time() - step_start)                               # s, the replay's own work
        estimates.append(estimate)
        history = replay_history(cams, setup.fps, estimates, work_seconds)
        save_replay_history(setup, history)
        if after_estimate is not None:
            after_estimate(history)
        step_start = time.time()
    return history






#========================================#
# OUTPUT
#========================================#

def results_path(name: str, file_name: str) -> str:
    """Where a script's output goes: results/<name>/<file_name> (the folder is made)."""
    folder = os.path.join(RESULTS_DIR, name)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, file_name)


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
def report_to_file(name: str) -> Iterator[None]:
    """Print to the terminal and to results/<name>/REPORT_NAME at the same time (overwritten each run).

    Only stdout is copied: tqdm bars go to stderr, so they stay out of the file.
    """
    path = results_path(name, REPORT_NAME)
    with open(path, "w", encoding="utf-8") as file, redirect_stdout(_Tee(sys.stdout, file)):
        yield
        print(f"\n  report saved to {path}")
