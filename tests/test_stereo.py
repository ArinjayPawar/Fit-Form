"""Unit tests for Block 109: Optional Calibrated Stereo 3D Triangulation & 2D Fallback."""

import cv2
import numpy as np
import pytest

from backend.modules.stereo import StereoReconstructor, make_sample_orthogonal_calibration
from backend.schemas import (
    LandmarkPoint,
    StereoCalibrationConfig,
    StereoCameraIntrinsics,
    StereoExtrinsics,
)


def test_stereo_triangulation_recovers_exact_3d_points_and_angles():
    engine = StereoReconstructor()
    cfg = make_sample_orthogonal_calibration(640, 480)
    status = engine.load_and_validate(cfg)
    assert status.valid is True
    assert status.active is True

    # Ground-truth 3D points forming a 90-degree knee bend at index 25
    gt = {
        23: np.array([-14.0, 0.0, 170.0]),   # hip
        25: np.array([-14.0, 44.0, 170.0]),  # knee (44 cm below hip)
        27: np.array([-14.0, 44.0, 214.0]),  # ankle (44 cm behind knee -> exact 90 deg!)
        11: np.array([-18.0, -50.0, 170.0]),
    }
    idxs = sorted(gt.keys())
    pts3 = np.array([gt[i] for i in idxs], dtype=np.float64)

    proj1, _ = cv2.projectPoints(pts3, engine.rvec1, engine.tvec1, engine.K1, engine.D1)
    proj2, _ = cv2.projectPoints(pts3, engine.rvec2, engine.tvec2, engine.K2, engine.D2)
    proj1 = proj1.reshape(-1, 2)
    proj2 = proj2.reshape(-1, 2)

    front_lms = [
        LandmarkPoint(index=i, name=f"lm_{i}", x=float(proj1[k, 0] / 640), y=float(proj1[k, 1] / 480),
                      visibility=0.98, px=float(proj1[k, 0]), py=float(proj1[k, 1]))
        for k, i in enumerate(idxs)
    ]
    side_lms = [
        LandmarkPoint(index=i, name=f"lm_{i}", x=float(proj2[k, 0] / 640), y=float(proj2[k, 1] / 480),
                      visibility=0.98, px=float(proj2[k, 0]), py=float(proj2[k, 1]))
        for k, i in enumerate(idxs)
    ]

    res = engine.triangulate_landmarks(front_lms, side_lms, (640, 480), (640, 480), exercise="squat")
    assert res["active"] is True
    assert res["mean_reprojection_error_px"] < 0.05
    assert res["angles_3d"]["left_knee_3d"] == pytest.approx(90.0, abs=0.2)

    rec = {pt["index"]: np.array([pt["x"], pt["y"], pt["z"]]) for pt in res["landmarks_3d"]}
    for i in idxs:
        assert np.linalg.norm(rec[i] - gt[i]) < 0.1  # < 1 mm recovery accuracy


def test_invalid_calibration_and_resolution_mismatch_fallback_to_2d():
    engine = StereoReconstructor()

    # Non-orthogonal R, zero T, negative focal length
    bad_cfg = StereoCalibrationConfig(
        name="Broken Rig",
        camera_front=StereoCameraIntrinsics(width=640, height=480, camera_matrix=[[-500, 0, 320], [0, 500, 240], [0, 0, 1]]),
        camera_side=StereoCameraIntrinsics(width=640, height=480, camera_matrix=[[500, 0, 320], [0, 500, 240], [0, 0, 1]]),
        extrinsics=StereoExtrinsics(R=[[2, 0, 0], [0, 1, 0], [0, 0, 1]], T=[0.0, 0.0, 0.0]),
    )
    st = engine.load_and_validate(bad_cfg)
    assert st.valid is False
    assert st.active is False
    assert len(st.errors) >= 3

    # Valid calibration but mismatched active frame resolution -> graceful 2D fallback
    engine.load_and_validate(make_sample_orthogonal_calibration(640, 480))
    res = engine.triangulate_landmarks([], [], (1280, 720), (640, 480), exercise="squat")
    assert res["active"] is False
    assert "Resolution mismatch" in res["reason"]
