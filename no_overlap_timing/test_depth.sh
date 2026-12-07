#!/usr/bin/env bash
# 60 s check: only nearby stereo points for the metric rig motion
set -e
CALIB="data/calib/cam_calibration/*/*imucam.yaml"
python no_overlap_timing/run_newer_college.py --bag "data/quad_easy/*.bag" --calib "$CALIB" --sequence quad_easy \
    --duration 60 --max_depth 8 --out results/experiments/no_overlap_newer_college/quad_easy_60s_depth8
