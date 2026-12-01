"""Multi camera extrinsic calibration pipeline. Steps run in folder order:
step0_data, step1_features, step2_correspondences, step3_pair_check,
step4_pnp_poses, step5_bundle_adjustment, then evaluation."""
