"""Block 104: Pose-Landmark Detection and Body-Segmentation Unit.

Uses MediaPipe Pose Landmarker (Tasks API) with built-in body segmentation masks
to extract 33 normalized + pixel-space body landmarks and foreground silhouettes
(M_F, M_S) from front/side still images and live exercise camera frames.
"""

from __future__ import annotations

import base64
import threading
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from backend.schemas import LandmarkPoint

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "pose_landmarker_full.task"

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]


def decode_image_bytes(raw: bytes) -> np.ndarray:
    """Decode raw uploaded JPEG/PNG/WEBP image bytes into a BGR numpy array."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Unable to decode image data. Provide a valid PNG, JPEG, or WebP file.")
    return img


def decode_base64_frame(data_url: str) -> np.ndarray:
    """Decode a data URL or raw base64 image frame sent over WebSocket/HTTP."""
    if "," in data_url:
        _, payload = data_url.split(",", 1)
    else:
        payload = data_url
    raw = base64.b64decode(payload)
    return decode_image_bytes(raw)


class PoseVisionEngine:
    """Thread-safe MediaPipe Pose Landmarker + Body Segmentation wrapper (Block 104)."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._lock_seg = threading.Lock()
        self._lock_live = threading.Lock()
        self._seg_landmarker: Optional[vision.PoseLandmarker] = None
        self._live_landmarker: Optional[vision.PoseLandmarker] = None

    @property
    def model_available(self) -> bool:
        return self.model_path.exists() and self.model_path.stat().st_size > 100_000

    def _get_seg_landmarker(self) -> vision.PoseLandmarker:
        if self._seg_landmarker is None:
            if not self.model_available:
                raise RuntimeError(
                    f"MediaPipe Pose Landmarker model not found at {self.model_path}. "
                    "Ensure models/pose_landmarker_full.task is downloaded."
                )
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.35,
                min_pose_presence_confidence=0.35,
                min_tracking_confidence=0.35,
                output_segmentation_masks=True,
            )
            self._seg_landmarker = vision.PoseLandmarker.create_from_options(opts)
        return self._seg_landmarker

    def _get_live_landmarker(self) -> vision.PoseLandmarker:
        if self._live_landmarker is None:
            if not self.model_available:
                raise RuntimeError(
                    f"MediaPipe Pose Landmarker model not found at {self.model_path}."
                )
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.40,
                min_pose_presence_confidence=0.40,
                min_tracking_confidence=0.40,
                output_segmentation_masks=False,
            )
            self._live_landmarker = vision.PoseLandmarker.create_from_options(opts)
        return self._live_landmarker

    def _convert_landmarks(
        self, raw_landmarks: list, width: int, height: int
    ) -> List[LandmarkPoint]:
        out: List[LandmarkPoint] = []
        for idx, lm in enumerate(raw_landmarks):
            name = LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"lm_{idx}"
            vis = float(getattr(lm, "visibility", 0.0) or 0.0)
            pres = float(getattr(lm, "presence", vis) or vis)
            conf = max(0.0, min(1.0, 0.7 * vis + 0.3 * pres))
            out.append(
                LandmarkPoint(
                    index=idx,
                    name=name,
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=conf,
                    px=float(lm.x * width),
                    py=float(lm.y * height),
                )
            )
        return out

    def detect_pose_and_silhouette(
        self, image_bgr: np.ndarray, mask_threshold: float = 0.45
    ) -> Tuple[List[LandmarkPoint], np.ndarray]:
        """Extract 33 pose landmarks and binary foreground silhouette mask (0/255)."""
        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock_seg:
            detector = self._get_seg_landmarker()
            result = detector.detect(mp_img)

        if not result.pose_landmarks:
            raise ValueError(
                "No human pose detected in image. Ensure a full-body view with clear lighting."
            )

        landmarks = self._convert_landmarks(result.pose_landmarks[0], w, h)

        # Extract segmentation mask from MediaPipe Pose Landmarker
        if result.segmentation_masks and len(result.segmentation_masks) > 0:
            raw_mask = result.segmentation_masks[0].numpy_view()
            if raw_mask.ndim == 3:
                raw_mask = raw_mask[:, :, 0]
            if raw_mask.shape[:2] != (h, w):
                raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            if raw_mask.dtype != np.uint8:
                mask_u8 = (raw_mask >= mask_threshold).astype(np.uint8) * 255
            else:
                mask_u8 = (raw_mask >= int(mask_threshold * 255)).astype(np.uint8) * 255
        else:
            # Fallback silhouette via GrabCut seeded from pose bounding box if mask missing
            mask_u8 = self._fallback_grabcut_mask(image_bgr, landmarks)

        return landmarks, mask_u8

    def detect_pose_fast(self, image_bgr: np.ndarray) -> Optional[List[LandmarkPoint]]:
        """Fast 33-landmark pose extraction for live exercise frames."""
        h, w = image_bgr.shape[:2]
        # Downscale huge frames to speed up real-time WebSocket processing while preserving pixel scale
        scale = 1.0
        proc = image_bgr
        max_side = max(h, w)
        if max_side > 640:
            scale = 640.0 / float(max_side)
            proc = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        rgb = np.ascontiguousarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock_live:
            detector = self._get_live_landmarker()
            result = detector.detect(mp_img)

        if not result.pose_landmarks:
            return None

        # Convert using original (w, h) so pixel coords match calibration resolution
        return self._convert_landmarks(result.pose_landmarks[0], w, h)

    @staticmethod
    def _fallback_grabcut_mask(
        image_bgr: np.ndarray, landmarks: List[LandmarkPoint]
    ) -> np.ndarray:
        """Fallback silhouette mask using pose-guided GrabCut if segmentation mask is unavailable."""
        h, w = image_bgr.shape[:2]
        xs = [lm.px for lm in landmarks if lm.visibility > 0.2]
        ys = [lm.py for lm in landmarks if lm.visibility > 0.2]
        if not xs or not ys:
            return np.zeros((h, w), dtype=np.uint8)

        pad_x = int(max(20, 0.12 * w))
        pad_y = int(max(20, 0.08 * h))
        x0 = max(1, int(min(xs)) - pad_x)
        y0 = max(1, int(min(ys)) - pad_y)
        x1 = min(w - 2, int(max(xs)) + pad_x)
        y1 = min(h - 2, int(max(ys)) + pad_y)

        gc_mask = np.zeros((h, w), dtype=np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(image_bgr, gc_mask, (x0, y0, max(10, x1 - x0), max(10, y1 - y0)), bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
            return np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            out = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(out, (x0, y0), (x1, y1), 255, -1)
            return out

    def close(self) -> None:
        if self._seg_landmarker is not None:
            self._seg_landmarker.close()
            self._seg_landmarker = None
        if self._live_landmarker is not None:
            self._live_landmarker.close()
            self._live_landmarker = None
