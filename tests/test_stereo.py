"""Unit tests for Block 109: Optional Calibrated Stereo 3D Triangulation & 2D Fallback."""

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

    gt = {
        23: np.array([-14.0, 0.0, 170.0]),
        25: np.array([-14.0, 44.0, 170.0]),
        27: np.array([-14.0, 44.0, 214.0]),
        11: np.array([-18.0, -50.0, 170.0]),
    }
    idxs = sorted(gt.keys())
    pts3 = np.array([gt[i] for i in idxs], dtype=np.float64)

    proj1, proj2 = engine.project_pair(pts3)

    front_lms = [
        LandmarkPoint(
            index=i, name=f"lm_{i}", x=float(proj1[k, 0] / 640), y=float(proj1[k, 1] / 480),
            visibility=0.98, px=float(proj1[k, 0]), py=float(proj1[k, 1]),
        )
        for k, i in enumerate(idxs)
    ]
    side_lms = [
        LandmarkPoint(
            index=i, name=f"lm_{i}", x=float(proj2[k, 0] / 640), y=float(proj2[k, 1] / 480),
            visibility=0.98, px=float(proj2[k, 0]), py=float(proj2[k, 1]),
        )
        for k, i in enumerate(idxs)
    ]

    res = engine.triangulate_landmarks(front_lms, side_lms, (640, 480), (640, 480), exercise="squat")
    assert res["active"] is True
    assert res["mean_reprojection_error_px"] < 0.05
    assert res["angles_3d"]["left_knee_3d"] == pytest.approx(90.0, abs=0.2)

    rec = {pt["index"]: np.array([pt["x"], pt["y"], pt["z"]]) for pt in res["landmarks_3d"]}
    for i in idxs:
        assert np.linalg.norm(rec[i] - gt[i]) < 0.1


def test_invalid_calibration_and_resolution_mismatch_fallback_to_2d():
    engine = StereoReconstructor()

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

    engine.load_and_validate(make_sample_orthogonal_calibration(640, 480))
    res = engine.triangulate_landmarks([], [], (1280, 720), (640, 480), exercise="squat")
    assert res["active"] is False
    assert "Resolution mismatch" in res["reason"]
