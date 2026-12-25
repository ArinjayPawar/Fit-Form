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
LITE_MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"

MIRROR_SWAP_MAP = {
    0: 0,
    1: 4, 4: 1, 2: 5, 5: 2, 3: 6, 6: 3,
    7: 8, 8: 7, 9: 10, 10: 9,
    11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15,
    17: 18, 18: 17, 19: 20, 20: 19, 21: 22, 22: 21,
    23: 24, 24: 23, 25: 26, 26: 25, 27: 28, 28: 27,
    29: 30, 30: 29, 31: 32, 32: 31,
}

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
        self._seg_lite_landmarker: Any = None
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

    def _get_seg_landmarker(self, lite: bool = False) -> Any:
        if lite:
            if self._seg_lite_landmarker is None and LITE_MODEL_PATH.exists():
                _, BaseOptions, vision = self._import_mediapipe()
                opts = vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(LITE_MODEL_PATH)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=0.10,
                    min_pose_presence_confidence=0.10,
                    min_tracking_confidence=0.10,
                    output_segmentation_masks=True,
                )
                self._seg_lite_landmarker = vision.PoseLandmarker.create_from_options(opts)
            return self._seg_lite_landmarker

        if self._seg_landmarker is None:
            if not self.model_available:
                raise RuntimeError(f"Pose Landmarker model not found at {self.model_path}.")
            _, BaseOptions, vision = self._import_mediapipe()
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.12,
                min_pose_presence_confidence=0.12,
                min_tracking_confidence=0.12,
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

    def _score_landmarks(self, lms: List[LandmarkPoint]) -> float:
        by_idx = {lm.index: lm for lm in lms}
        left_v = float(np.mean([by_idx[i].visibility for i in (11, 23, 25, 27, 29) if i in by_idx]))
        right_v = float(np.mean([by_idx[i].visibility for i in (12, 24, 26, 28, 30) if i in by_idx]))
        best_side = max(left_v, right_v)
        ys = [max(0.0, min(1.0, lm.y)) for lm in lms if lm.visibility >= 0.15]
        v_span = (max(ys) - min(ys)) if len(ys) >= 2 else 0.0
        head_y = by_idx[0].y if 0 in by_idx else 0.2
        hip_y = 0.5 * (by_idx[23].y + by_idx[24].y) if (23 in by_idx and 24 in by_idx) else 0.6
        upright_bonus = 0.20 if hip_y > head_y + 0.08 else -0.25
        return 0.55 * best_side + 0.35 * min(1.0, v_span / 0.65) + upright_bonus

    def _run_seg_pass(
        self,
        image_rgb: np.ndarray,
        pad_ratio: float = 0.18,
        mirror_x: bool = False,
        enhance: bool = False,
        use_lite: bool = False,
        mask_threshold: float = 0.36,
    ) -> Optional[Tuple[List[LandmarkPoint], np.ndarray, float]]:
        h, w = image_rgb.shape[:2]
        mp, _, _ = self._import_mediapipe()

        work = image_rgb
        if enhance:
            work_f = work.astype(np.float32)
            p2, p98 = np.percentile(work_f, (2, 98))
            if p98 - p2 > 12.0:
                work_f = np.clip((work_f - p2) * (240.0 / (p98 - p2)) + 8.0, 0.0, 255.0)
            if float(np.mean(work_f)) < 115.0:
                work_f = np.clip(((work_f / 255.0) ** 0.85) * 255.0, 0.0, 255.0)
            work = work_f.astype(np.uint8)

        if mirror_x:
            work = np.ascontiguousarray(work[:, ::-1, :])

        # Resize to fast/reliable BlazePose working size (~720px max side)
        sc = min(1.0, 720.0 / float(max(h, w)))
        dw = max(16, int(round(w * sc)))
        dh = max(16, int(round(h * sc)))
        if sc < 1.0:
            work = np.asarray(Image.fromarray(work).resize((dw, dh), Image.Resampling.BILINEAR), dtype=np.uint8)

        pad_x = int(round(dw * pad_ratio))
        pad_y = int(round(dh * pad_ratio))
        if pad_x > 0 or pad_y > 0:
            border = np.concatenate(
                [work[:2, :, :].reshape(-1, 3), work[:, :2, :].reshape(-1, 3), work[:, -2:, :].reshape(-1, 3)],
                axis=0,
            )
            bg_col = np.median(border, axis=0).astype(np.uint8)
            padded = np.empty((dh + 2 * pad_y, dw + 2 * pad_x, 3), dtype=np.uint8)
            padded[:, :] = bg_col
            padded[pad_y : pad_y + dh, pad_x : pad_x + dw] = work
        else:
            padded = np.ascontiguousarray(work)

        ch, cw = padded.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(padded))

        with self._lock_seg:
            detector = self._get_seg_landmarker(lite=use_lite)
            if detector is None:
                return None
            result = detector.detect(mp_img)

        if not result.pose_landmarks:
            return None

        raw_lms = result.pose_landmarks[0]
        unmapped: List[LandmarkPoint] = []
        for idx in range(len(raw_lms)):
            src_idx = MIRROR_SWAP_MAP.get(idx, idx) if mirror_x else idx
            lm = raw_lms[src_idx]
            u = ((float(lm.x) * cw) - pad_x) / float(dw)
            v = ((float(lm.y) * ch) - pad_y) / float(dh)
            if mirror_x:
                u = 1.0 - u
            name = LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"lm_{idx}"
            vis = float(getattr(lm, "visibility", 0.0) or 0.0)
            pres = float(getattr(lm, "presence", vis) or vis)
            conf = max(0.0, min(1.0, 0.7 * vis + 0.3 * pres))
            unmapped.append(
                LandmarkPoint(
                    index=idx,
                    name=name,
                    x=u,
                    y=v,
                    z=float(lm.z),
                    visibility=conf,
                    px=float(max(0.0, min(float(w), u * w))),
                    py=float(max(0.0, min(float(h), v * h))),
                )
            )

        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        if result.segmentation_masks and len(result.segmentation_masks) > 0:
            raw_mask = result.segmentation_masks[0].numpy_view()
            if raw_mask.ndim == 3:
                raw_mask = raw_mask[:, :, 0]
            mh, mw = raw_mask.shape[:2]
            if raw_mask.dtype != np.uint8:
                full_m = (raw_mask >= mask_threshold).astype(np.uint8) * 255
            else:
                full_m = (raw_mask >= int(mask_threshold * 255)).astype(np.uint8) * 255
            sx0 = int(round((pad_x / float(cw)) * mw))
            sy0 = int(round((pad_y / float(ch)) * mh))
            sx1 = max(sx0 + 1, int(round(((pad_x + dw) / float(cw)) * mw)))
            sy1 = max(sy0 + 1, int(round(((pad_y + dh) / float(ch)) * mh)))
            crop = full_m[sy0:sy1, sx0:sx1]
            if mirror_x:
                crop = crop[:, ::-1]
            pil_m = Image.fromarray(crop, mode="L").resize((w, h), Image.Resampling.BILINEAR)
            mask_u8 = (np.asarray(pil_m, dtype=np.uint8) >= 127).astype(np.uint8) * 255

        score = self._score_landmarks(unmapped)
        return unmapped, mask_u8, score

    def detect_pose_and_silhouette(
        self, image_rgb: np.ndarray, mask_threshold: float = 0.55
    ) -> Tuple[List[LandmarkPoint], np.ndarray]:
        """Multi-pass pose & silhouette extraction resilient to tight framing, side profiles & lighting."""
        passes = [
            {"pad_ratio": 0.18, "mirror_x": False, "enhance": False, "use_lite": False},
            {"pad_ratio": 0.28, "mirror_x": False, "enhance": True, "use_lite": False},
            {"pad_ratio": 0.22, "mirror_x": True, "enhance": False, "use_lite": False},
            {"pad_ratio": 0.22, "mirror_x": False, "enhance": True, "use_lite": True},
            {"pad_ratio": 0.0, "mirror_x": False, "enhance": True, "use_lite": False},
        ]
        best: Optional[Tuple[List[LandmarkPoint], np.ndarray, float]] = None
        for cfg in passes:
            cand = self._run_seg_pass(image_rgb, mask_threshold=mask_threshold, **cfg)
            if cand is None:
                continue
            if best is None or cand[2] > best[2]:
                best = cand
            fg_ratio = float(np.count_nonzero(cand[1])) / float(max(cand[1].size, 1))
            if cand[2] >= 0.72 and 0.025 <= fg_ratio <= 0.80:
                return cand[0], cand[1]

        if best is not None:
            return best[0], best[1]

        raise ValueError("No human pose detected in image after multi-pass scan. Ensure full head-to-heel visibility.")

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
        if self._seg_lite_landmarker is not None:
            self._seg_lite_landmarker.close()
            self._seg_lite_landmarker = None
        if self._live_landmarker is not None:
            self._live_landmarker.close()
            self._live_landmarker = None
