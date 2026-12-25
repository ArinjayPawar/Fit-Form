"""Block 104: Pose-Landmark Detection and Body-Segmentation Unit.

Uses Pillow for serverless-safe image decoding (zero libGL.so.1 crash risk) and
lazily loads Python MediaPipe Pose Landmarker when installed locally. In serverless
environments (e.g. Vercel), browser MediaPipe WebGL/WASM executes Block 104 at
60 FPS client-side and streams extracted landmarks & silhouettes to Blocks 105-109.
"""

from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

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
    """Decode uploaded PNG/JPEG/WebP bytes into an RGB uint8 numpy array via Pillow."""
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Unable to decode image data: {exc}") from exc


def decode_mask_bytes(raw: bytes, target_size: Tuple[int, int]) -> np.ndarray:
    """Decode an uploaded silhouette mask PNG into a (H, W) binary uint8 array."""
    img = Image.open(io.BytesIO(raw)).convert("L")
    w, h = target_size
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    return (arr >= 127).astype(np.uint8) * 255


def decode_base64_frame(data_url: str) -> np.ndarray:
    if "," in data_url:
        _, payload = data_url.split(",", 1)
    else:
        payload = data_url
    return decode_image_bytes(base64.b64decode(payload))


class PoseVisionEngine:
    """Thread-safe lazy MediaPipe Pose Landmarker wrapper (Block 104)."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._lock_seg = threading.Lock()
        self._lock_live = threading.Lock()
        self._seg_landmarker: Any = None
        self._live_landmarker: Any = None

    @property
    def model_available(self) -> bool:
        return self.model_path.exists() and self.model_path.stat().st_size > 100_000

    def _import_mediapipe(self) -> Tuple[Any, Any, Any]:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            return mp, BaseOptions, vision
        except Exception as exc:
            raise RuntimeError(
                f"Server-side Python MediaPipe is unavailable in this serverless runtime ({exc}). "
                "Use client-side WebGL MediaPipe extraction via /api/anthropometry/analyze-extracted."
            ) from exc

    def _get_seg_landmarker(self) -> Any:
        if self._seg_landmarker is None:
            if not self.model_available:
                raise RuntimeError(f"Pose Landmarker model not found at {self.model_path}.")
            _, BaseOptions, vision = self._import_mediapipe()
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

    def _get_live_landmarker(self) -> Any:
        if self._live_landmarker is None:
            if not self.model_available:
                raise RuntimeError(f"Pose Landmarker model not found at {self.model_path}.")
            _, BaseOptions, vision = self._import_mediapipe()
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

    def _convert_landmarks(self, raw_landmarks: list, width: int, height: int) -> List[LandmarkPoint]:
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
        self, image_rgb: np.ndarray, mask_threshold: float = 0.45
    ) -> Tuple[List[LandmarkPoint], np.ndarray]:
        """Extract 33 pose landmarks and binary foreground silhouette mask (0/255)."""
        h, w = image_rgb.shape[:2]
        mp, _, _ = self._import_mediapipe()
        rgb = np.ascontiguousarray(image_rgb)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock_seg:
            detector = self._get_seg_landmarker()
            result = detector.detect(mp_img)

        if not result.pose_landmarks:
            raise ValueError("No human pose detected in image. Ensure a full-body view with clear lighting.")

        landmarks = self._convert_landmarks(result.pose_landmarks[0], w, h)

        if result.segmentation_masks and len(result.segmentation_masks) > 0:
            raw_mask = result.segmentation_masks[0].numpy_view()
            if raw_mask.ndim == 3:
                raw_mask = raw_mask[:, :, 0]
            if raw_mask.shape[:2] != (h, w):
                pil_m = Image.fromarray((np.clip(raw_mask, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
                pil_m = pil_m.resize((w, h), Image.Resampling.BILINEAR)
                mask_u8 = (np.asarray(pil_m, dtype=np.uint8) >= int(mask_threshold * 255)).astype(np.uint8) * 255
            else:
                if raw_mask.dtype != np.uint8:
                    mask_u8 = (raw_mask >= mask_threshold).astype(np.uint8) * 255
                else:
                    mask_u8 = (raw_mask >= int(mask_threshold * 255)).astype(np.uint8) * 255
        else:
            mask_u8 = np.zeros((h, w), dtype=np.uint8)

        return landmarks, mask_u8

    def detect_pose_fast(self, image_rgb: np.ndarray) -> Optional[List[LandmarkPoint]]:
        h, w = image_rgb.shape[:2]
        mp, _, _ = self._import_mediapipe()
        proc = image_rgb
        if max(h, w) > 640:
            sc = 640.0 / float(max(h, w))
            proc = np.asarray(
                Image.fromarray(image_rgb).resize((int(w * sc), int(h * sc)), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(proc))
        with self._lock_live:
            detector = self._get_live_landmarker()
            result = detector.detect(mp_img)
        if not result.pose_landmarks:
            return None
        return self._convert_landmarks(result.pose_landmarks[0], w, h)

    def close(self) -> None:
        if self._seg_landmarker is not None:
            self._seg_landmarker.close()
            self._seg_landmarker = None
        if self._live_landmarker is not None:
            self._live_landmarker.close()
            self._live_landmarker = None
