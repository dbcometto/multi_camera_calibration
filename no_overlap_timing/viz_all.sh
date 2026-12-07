#!/usr/bin/env bash
# step-by-step figures for both sequences, from a 30 s window in the middle of each
set -e
CALIB="data/calib/cam_calibration/*/*imucam.yaml"
python no_overlap_timing/visualize_no_overlap.py --bag "data/quad_easy/*.bag" --calib "$CALIB" --sequence quad_easy
python no_overlap_timing/visualize_no_overlap.py --bag "data/quad_medium/*.bag" --calib "$CALIB" --sequence quad_medium
