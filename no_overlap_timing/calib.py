import re

import cv2
import numpy as np
import yaml


class Camera:
    def __init__(self, name, intrinsics, dist, dist_model, size):
        fu, fv, cu, cv_ = intrinsics
        self.name = name
        self.K = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1]], dtype=np.float64)
        self.D = np.asarray(dist, dtype=np.float64)
        self.dist_model = dist_model
        self.size = tuple(size)
        self.focal = 0.5 * (fu + fv)
        self.T_cam_imu = None
        self.T_cam_first = None
        self.file_index = None

    def normalize(self, pts_px, max_tan=3.5):
        # pixel coordinates -> undistorted normalized image plane, dropping rays too close to 90 degrees
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2)), np.zeros(0, dtype=bool)
        if self.dist_model == "equidistant":
            und = cv2.fisheye.undistortPoints(pts, self.K, self.D)
        elif self.dist_model == "radtan":
            und = cv2.undistortPoints(pts, self.K, self.D)
        elif self.dist_model == "none":
            und = cv2.undistortPoints(pts, self.K, None)
        else:
            raise NotImplementedError(f"distortion model '{self.dist_model}' is not supported")
        und = und.reshape(-1, 2)
        ok = np.isfinite(und).all(axis=1) & (np.linalg.norm(und, axis=1) < max_tan)
        return und, ok


def _cam_id(entry, key):
    match = re.search(r"cam\d+", entry.get("rostopic", ""))
    return match.group(0) if match else key


def load_kalibr(paths):
    cams = {}
    for index, path in enumerate(paths):
        with open(path) as f:
            data = yaml.safe_load(f)
        keys = sorted((k for k in data if re.fullmatch(r"cam\d+", k)), key=lambda k: int(k[3:]))
        T_prev_first = np.eye(4)
        for n, key in enumerate(keys):
            entry = data[key]
            model = entry.get("camera_model", "pinhole")
            if model != "pinhole":
                raise NotImplementedError(f"camera model '{model}' is not supported, only pinhole")
            cam = Camera(_cam_id(entry, key), entry["intrinsics"], entry.get("distortion_coeffs", []),
                         entry.get("distortion_model", "none"), entry["resolution"])
            if "T_cam_imu" in entry:
                cam.T_cam_imu = np.array(entry["T_cam_imu"], dtype=np.float64)
            if n == 0:
                T_cam_first = np.eye(4)
            elif "T_cn_cnm1" in entry:
                T_cam_first = np.array(entry["T_cn_cnm1"], dtype=np.float64) @ T_prev_first
            else:
                T_cam_first = None
            cam.T_cam_first = T_cam_first
            cam.file_index = index
            T_prev_first = T_cam_first if T_cam_first is not None else np.eye(4)
            cams[cam.name] = cam
    return cams


def relative_extrinsic(cams, ref, other):
    # T_ref_other maps points from the other camera's frame into the reference camera's frame
    a, b = cams[ref], cams[other]
    if a.T_cam_imu is not None and b.T_cam_imu is not None:
        return a.T_cam_imu @ np.linalg.inv(b.T_cam_imu)
    if a.file_index == b.file_index and a.T_cam_first is not None and b.T_cam_first is not None:
        return a.T_cam_first @ np.linalg.inv(b.T_cam_first)
    raise ValueError(f"no calibration chain links {ref} and {other}")
