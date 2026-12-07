#!/usr/bin/env bash
# full runs on both sequences with the default settings, one after the other
set -e
CALIB="data/calib/cam_calibration/*/*imucam.yaml"
python no_overlap_timing/run_newer_college.py --bag "data/quad_easy/*.bag" --calib "$CALIB" --sequence quad_easy
python no_overlap_timing/run_newer_college.py --bag "data/quad_medium/*.bag" --calib "$CALIB" --sequence quad_medium
