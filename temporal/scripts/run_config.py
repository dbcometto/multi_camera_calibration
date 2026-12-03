"""Run settings shared by the temporal scripts, so every script sees the same offsets and window."""
import argparse
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from typing import TextIO

from temporal.timing_pipeline.step0_data.loader import SEQ


#========================================#
# CONFIG
#========================================#

CAMS = ["00_00", "00_01", "00_02", "00_03", "00_04", "00_07",
        "00_13", "00_18", "00_21", "00_24", "00_28", "00_29"]   # the first is the reference (s = 0)
OFFSET_STD = 0.5            # s
SEED = 20250530
MAX_OFFSET = 1.0            # s; hard bound on |s|
WINDOW_START = None         # s of local time; None = MAX_OFFSET, so every camera fits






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


def window_start(args: argparse.Namespace) -> float:
    """The window's start in local time (s): --start, or --max-offset so every camera fits."""
    return args.max_offset if args.start is None else args.start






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
