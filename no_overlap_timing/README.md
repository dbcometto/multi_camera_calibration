# Moving rig, no overlap: Newer College

Estimates, for each side camera of the Newer College Alphasense rig (cam3, cam4):

1. Time offset to the reference camera (cam1), using background splines: each camera measures its own
   angular velocity from the static scene, a cubic B-spline is fit to the reference camera's rate, and the
   side camera's rates are aligned to it. No shared view is needed.
2. Extrinsics T_ref_side by hand-eye calibration (A X = X B), with metric scale from the front stereo pair
   (cam1 + cam0) and up-to-scale motion from the side camera. Run with timing corrected and not corrected.

A known offset (`--inject_ms`, default +37 ms for cam3 and -23 ms for cam4) is added to the side cameras'
timestamps, since the dataset itself is hardware-synchronized. Errors are measured against that offset and
against the Kalibr extrinsics.

Cameras are never matched across the front/side boundary, so the side cameras are treated as having no overlap.

## Run

    pip install -r requirements.txt
    python check_synthetic.py
    python run_newer_college.py --bag data/quad_easy/*.bag --calib data/calib/*.yaml --sequence quad_easy

Outputs go to `results/experiments/no_overlap_newer_college/<sequence>/`: `summary.json`,
`online_<cam>.csv` and figures.
