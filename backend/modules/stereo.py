"""Block 109: Optional Calibrated Stereo 3D Landmark Reconstruction Unit.

Implements Section 9.7, Algorithm 1 Step 12, and Claim 9 of FitForm using pure NumPy:
- Validates camera calibration matrices (K1, D1, K2, D2, R, T) and frame resolutions.
- Reconstructs 3D world landmark coordinates (X, Y, Z) from corresponding front & side
  2D pose landmarks via iterative Brown-Conrady undistortion + DLT SVD triangulation.
- Computes mean reprojection error (px) and true 3D joint angles for active exercises.
- Gracefully disables and falls back to 2D exercise analysis whenever calibration is
  absent, invalid, or mismatched with active camera resolution.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.modules.exercise import compute_joint_angle
from backend.schemas import (
    LandmarkPoint,
    StereoCalibrationConfig,
    StereoCameraIntrinsics,
    StereoExtrinsics,
    StereoValidationResponse,
)

STEREO_CORE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30]


def make_sample_orthogonal_calibration(width: int = 640, height: int = 480) -> StereoCalibrationConfig:
    """Create a physically consistent sample front+side stereo calibration (90-deg rig)."""
    fx = float(max(width, height)) * 1.05
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
    R = [
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ]
    T = [200.0, 0.0, 200.0]  # cm
    return StereoCalibrationConfig(
        name="Sample Orthogonal Front+Side Rig (640x480)",
        units="cm",
        camera_front=StereoCameraIntrinsics(width=width, height=height, camera_matrix=K),
        camera_side=StereoCameraIntrinsics(width=width, height=height, camera_matrix=K),
        extrinsics=StereoExtrinsics(R=R, T=T),
    )


def project_points_pinhole(
    pts_3d: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> np.ndarray:
    """Project (N, 3) world points into pixel coordinates using K, D, R, T (Brown-Conrady)."""
    pts_cam = (R @ pts_3d.T + T.reshape(3, 1)).T  # (N, 3)
    z = np.where(np.abs(pts_cam[:, 2]) < 1e-9, 1e-9, pts_cam[:, 2])
    x = pts_cam[:, 0] / z
    y = pts_cam[:, 1] / z

    k1 = float(D[0]) if D.size > 0 else 0.0
    k2 = float(D[1]) if D.size > 1 else 0.0
    p1 = float(D[2]) if D.size > 2 else 0.0
    p2 = float(D[3]) if D.size > 3 else 0.0
    k3 = float(D[4]) if D.size > 4 else 0.0

    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * (r2 * r2) + k3 * (r2 * r2 * r2)
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return np.stack([u, v], axis=-1)


def undistort_points_norm(pts_px: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Undistort (N, 2) pixel coordinates into (N, 2) normalized camera plane coordinates."""
    u = pts_px[:, 0]
    v = pts_px[:, 1]
    yd = (v - K[1, 2]) / K[1, 1]
    xd = (u - K[0, 2] - K[0, 1] * yd) / K[0, 0]

    k1 = float(D[0]) if D.size > 0 else 0.0
    k2 = float(D[1]) if D.size > 1 else 0.0
    p1 = float(D[2]) if D.size > 2 else 0.0
    p2 = float(D[3]) if D.size > 3 else 0.0
    k3 = float(D[4]) if D.size > 4 else 0.0

    if abs(k1) + abs(k2) + abs(p1) + abs(p2) + abs(k3) < 1e-12:
        return np.stack([xd, yd], axis=-1)

    x = xd.copy()
    y = yd.copy()
    for _ in range(8):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * (r2 * r2) + k3 * (r2 * r2 * r2)
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (xd - dx) / np.where(np.abs(radial) < 1e-9, 1e-9, radial)
        y = (yd - dy) / np.where(np.abs(radial) < 1e-9, 1e-9, radial)
    return np.stack([x, y], axis=-1)


def triangulate_dlt(P1: np.ndarray, P2: np.ndarray, norm1: np.ndarray, norm2: np.ndarray) -> np.ndarray:
    """Linear Direct Linear Transform (DLT) SVD triangulation for N normalized pairs."""
    n = norm1.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        x1, y1 = norm1[i]
        x2, y2 = norm2[i]
        A = np.array(
            [
                x1 * P1[2] - P1[0],
                y1 * P1[2] - P1[1],
                x2 * P2[2] - P2[0],
                y2 * P2[2] - P2[1],
            ],
            dtype=np.float64,
        )
        _, _, vt = np.linalg.svd(A)
        X = vt[-1]
        if abs(X[3]) > 1e-10:
            out[i] = X[:3] / X[3]
    return out


class StereoReconstructor:
    """Optional calibrated stereo 3D reconstruction engine (Block 109)."""

    def __init__(self) -> None:
        self.config: Optional[StereoCalibrationConfig] = None
        self.valid: bool = False
        self.K1: Optional[np.ndarray] = None
        self.D1: Optional[np.ndarray] = None
        self.K2: Optional[np.ndarray] = None
        self.D2: Optional[np.ndarray] = None
        self.R1: np.ndarray = np.eye(3, dtype=np.float64)
        self.T1: np.ndarray = np.zeros((3, 1), dtype=np.float64)
        self.R: Optional[np.ndarray] = None
        self.T: Optional[np.ndarray] = None
        self.P1_norm: Optional[np.ndarray] = None
        self.P2_norm: Optional[np.ndarray] = None
        self.baseline: Optional[float] = None
        self.last_errors: List[str] = []
        self.last_warnings: List[str] = []

    def clear(self) -> StereoValidationResponse:
        self.config = None
        self.valid = False
        self.K1 = self.D1 = self.K2 = self.D2 = self.R = self.T = None
        self.P1_norm = self.P2_norm = None
        self.baseline = None
        self.last_errors = []
        self.last_warnings = []
        return self.status()

    def status(self) -> StereoValidationResponse:
        return StereoValidationResponse(
            valid=self.valid,
            active=self.valid,
            name=self.config.name if self.config else None,
            baseline=round(self.baseline, 2) if self.baseline is not None else None,
            units=self.config.units if self.config else "cm",
            errors=list(self.last_errors),
            warnings=list(self.last_warnings),
            fallback_mode="Active 3D Stereo Triangulation" if self.valid else "2D Exercise Analysis (Stereo Inactive)",
        )

    def load_and_validate(self, cfg: StereoCalibrationConfig) -> StereoValidationResponse:
        """Validate calibration matrices rigorously; disable stereo on any invalidity."""
        errors: List[str] = []
        warnings: List[str] = []

        try:
            K1 = np.asarray(cfg.camera_front.camera_matrix, dtype=np.float64)
            K2 = np.asarray(cfg.camera_side.camera_matrix, dtype=np.float64)
            D1 = np.asarray(cfg.camera_front.dist_coeffs, dtype=np.float64).reshape(-1)
            D2 = np.asarray(cfg.camera_side.dist_coeffs, dtype=np.float64).reshape(-1)
            R = np.asarray(cfg.extrinsics.R, dtype=np.float64)
            T = np.asarray(cfg.extrinsics.T, dtype=np.float64).reshape(3, 1)
        except Exception as exc:
            self.clear()
            self.last_errors = [f"Malformed matrix dimensions: {exc}"]
            return self.status()

        if K1.shape != (3, 3) or K2.shape != (3, 3):
            errors.append("Camera intrinsic matrices K1 and K2 must be 3x3.")
        if R.shape != (3, 3):
            errors.append("Extrinsic rotation matrix R must be 3x3.")
        if T.shape != (3, 1):
            errors.append("Extrinsic translation vector T must have length 3.")
        if D1.size not in (4, 5, 8, 12, 14) or D2.size not in (4, 5, 8, 12, 14):
            errors.append("Distortion coefficients must contain 4, 5, 8, 12, or 14 values.")

        for label, arr in (("K1", K1), ("K2", K2), ("D1", D1), ("D2", D2), ("R", R), ("T", T)):
            if not np.all(np.isfinite(arr)):
                errors.append(f"{label} contains NaN or infinite values.")

        if not errors:
            if K1[0, 0] <= 0 or K1[1, 1] <= 0 or K2[0, 0] <= 0 or K2[1, 1] <= 0:
                errors.append("Focal lengths fx and fy in K1/K2 must be strictly positive.")
            ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
            det_r = float(np.linalg.det(R))
            if ortho_err > 1e-2 or abs(det_r - 1.0) > 1e-2:
                errors.append(
                    f"Rotation matrix R is not a valid SO(3) rotation (ortho_err={ortho_err:.4f}, det={det_r:.4f})."
                )
            baseline = float(np.linalg.norm(T))
            if baseline < 1e-3:
                errors.append("Stereo baseline ||T|| is near zero; cameras cannot be co-located.")

            if not (0 < K1[0, 2] < cfg.camera_front.width and 0 < K1[1, 2] < cfg.camera_front.height):
                warnings.append("Front camera principal point lies outside calibrated image bounds.")
            if not (0 < K2[0, 2] < cfg.camera_side.width and 0 < K2[1, 2] < cfg.camera_side.height):
                warnings.append("Side camera principal point lies outside calibrated image bounds.")

        if errors:
            self.clear()
            self.last_errors = errors
            self.last_warnings = warnings
            return self.status()

        self.config = cfg
        self.K1, self.D1 = K1, D1
        self.K2, self.D2 = K2, D2
        self.R, self.T = R, T
        self.P1_norm = np.hstack([self.R1, self.T1])
        self.P2_norm = np.hstack([R, T])
        self.baseline = float(np.linalg.norm(T))
        self.valid = True
        self.last_errors = []
        self.last_warnings = warnings
        return self.status()

    def project_pair(self, pts_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) 3D points into front and side pixel coordinates."""
        assert self.K1 is not None and self.D1 is not None and self.K2 is not None and self.D2 is not None
        assert self.R is not None and self.T is not None
        p1 = project_points_pinhole(pts_3d, self.R1, self.T1, self.K1, self.D1)
        p2 = project_points_pinhole(pts_3d, self.R, self.T, self.K2, self.D2)
        return p1, p2

    def triangulate_landmarks(
        self,
        front_landmarks: List[LandmarkPoint],
        side_landmarks: List[LandmarkPoint],
        front_size: Tuple[int, int],
        side_size: Tuple[int, int],
        exercise: str = "squat",
        min_visibility: float = 0.35,
    ) -> Dict[str, Any]:
        """Triangulate matching 2D front & side landmarks into 3D world coordinates."""
        if not self.valid or self.config is None or self.P1_norm is None or self.P2_norm is None:
            return {
                "active": False,
                "reason": "No valid stereo calibration loaded; running 2D analysis.",
            }

        fw, fh = front_size
        sw, sh = side_size
        if (fw != self.config.camera_front.width or fh != self.config.camera_front.height) or (
            sw != self.config.camera_side.width or sh != self.config.camera_side.height
        ):
            return {
                "active": False,
                "reason": (
                    f"Resolution mismatch: active ({fw}x{fh}, {sw}x{sh}) != calibrated "
                    f"({self.config.camera_front.width}x{self.config.camera_front.height}, "
                    f"{self.config.camera_side.width}x{self.config.camera_side.height}). "
                    "Continuing with 2D exercise analysis."
                ),
            }

        fmap = {lm.index: lm for lm in front_landmarks}
        smap = {lm.index: lm for lm in side_landmarks}

        matched_ids: List[int] = []
        pts1_list: List[List[float]] = []
        pts2_list: List[List[float]] = []

        for idx in STEREO_CORE_INDICES:
            if idx in fmap and idx in smap:
                if fmap[idx].visibility >= min_visibility and smap[idx].visibility >= min_visibility:
                    matched_ids.append(idx)
                    pts1_list.append([fmap[idx].px, fmap[idx].py])
                    pts2_list.append([smap[idx].px, smap[idx].py])

        if len(matched_ids) < 3:
            return {
                "active": False,
                "reason": "Insufficient co-visible landmarks across front and side cameras.",
            }

        pts1 = np.asarray(pts1_list, dtype=np.float64)
        pts2 = np.asarray(pts2_list, dtype=np.float64)

        norm1 = undistort_points_norm(pts1, self.K1, self.D1)  # type: ignore[arg-type]
        norm2 = undistort_points_norm(pts2, self.K2, self.D2)  # type: ignore[arg-type]

        pts_3d = triangulate_dlt(self.P1_norm, self.P2_norm, norm1, norm2)

        proj1, proj2 = self.project_pair(pts_3d)
        err1 = np.linalg.norm(proj1 - pts1, axis=1)
        err2 = np.linalg.norm(proj2 - pts2, axis=1)
        mean_reproj_err = float(0.5 * (np.mean(err1) + np.mean(err2)))

        landmarks_3d: Dict[int, Dict[str, Any]] = {}
        for i, idx in enumerate(matched_ids):
            landmarks_3d[idx] = {
                "index": idx,
                "name": fmap[idx].name,
                "x": round(float(pts_3d[i, 0]), 3),
                "y": round(float(pts_3d[i, 1]), 3),
                "z": round(float(pts_3d[i, 2]), 3),
                "reproj_err_px": round(float(0.5 * (err1[i] + err2[i])), 2),
            }

        angles_3d: Dict[str, float] = {}

        def _a3(i1: int, i2: int, i3: int, label: str) -> None:
            if i1 in landmarks_3d and i2 in landmarks_3d and i3 in landmarks_3d:
                p1 = (landmarks_3d[i1]["x"], landmarks_3d[i1]["y"], landmarks_3d[i1]["z"])
                p2 = (landmarks_3d[i2]["x"], landmarks_3d[i2]["y"], landmarks_3d[i2]["z"])
                p3 = (landmarks_3d[i3]["x"], landmarks_3d[i3]["y"], landmarks_3d[i3]["z"])
                angles_3d[label] = round(compute_joint_angle(p1, p2, p3), 1)

        if exercise in ("squat", "lunge"):
            _a3(23, 25, 27, "left_knee_3d")
            _a3(24, 26, 28, "right_knee_3d")
        elif exercise in ("pushup", "bicep_curl"):
            _a3(11, 13, 15, "left_elbow_3d")
            _a3(12, 14, 16, "right_elbow_3d")
        elif exercise == "plank":
            _a3(11, 23, 27, "left_plank_align_3d")
            _a3(12, 24, 28, "right_plank_align_3d")

        return {
            "active": True,
            "units": self.config.units,
            "calibration_name": self.config.name,
            "mean_reprojection_error_px": round(mean_reproj_err, 2),
            "reconstructed_count": len(landmarks_3d),
            "landmarks_3d": list(landmarks_3d.values()),
            "angles_3d": angles_3d,
        }
