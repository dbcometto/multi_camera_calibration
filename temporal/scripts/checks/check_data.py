"""Check Step 0, the data loader: probe every video and measure each camera's motion signal (plot_data.py draws it).

1. Setup: load the cameras, probe every video (cached), run the checks on load, inject offsets.
2. Decode each camera's DATA_DURATION window for its motion signal (cached per camera).

plot_data.py imports this CONFIG.

Usage (from the repo folder):
    python temporal/scripts/checks/check_data.py
"""
import os
import sys

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from temporal.scripts.helpers.run_config import CAMS, cached_motion, setup_run  # noqa: E402


#========================================#
# CONFIG
#========================================#

DATA_DURATION = 10.0        # s of motion-signal window, from WINDOW_START






#========================================#
# MAIN
#========================================#

def main() -> None:
    """Probe the videos and measure the motion signals, each from its checkpoint where the CONFIG still matches."""
    setup = setup_run(DATA_DURATION)
    cached_motion(setup, CAMS)
    print(f"Probed {len(CAMS)} videos and measured their motion over {DATA_DURATION:g} s; run plot_data.py")


if __name__ == "__main__":
    main()
