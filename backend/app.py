"""Block 103 & 110: FitForm Python Web Server, REST API, WebSocket Live Engine, and Report Hub."""

from __future__ import annotations

import json
import math
import mimetypes
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel

# Ensure strict browser-compatible MIME types on Windows & Linux for ES modules & MediaPipe WASM
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/wasm", ".wasm")

from backend.modules.anthropometry import compute_dual_view_anthropometry
from backend.modules.exercise import ExerciseAnalyzer, ExerciseType
from backend.modules.exercise_ml import exercise_ml
from backend.modules.ifis import evaluate_ifis
from backend.modules.indices import DISCLAIMER_TEXT, calculate_anthropometric_indices
from backend.modules.stereo import StereoReconstructor, make_sample_orthogonal_calibration
from backend.modules.vision import (
    LANDMARK_NAMES,
    PoseVisionEngine,
    decode_base64_frame,
    decode_image_bytes,
    decode_mask_bytes,
)
from backend.schemas import (
    AnthropometryResponse,
    CombinedReport,
    ExerciseSessionSummary,
    LandmarkPoint,
    StereoCalibrationConfig,
    StereoValidationResponse,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELS_DIR = BASE_DIR / "models"

app = FastAPI(
    title="FitForm: Integrated Dual-View Anthropometry and Fitness Assessment System",
    version="1.0.0",
    description="Unified dual-view elliptical anthropometry, Atanassov IFIS uncertainty assessment, live 5-exercise pose tracking, and optional calibrated stereo 3D reconstruction.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

vision_engine = PoseVisionEngine()
stereo_engine = StereoReconstructor()


class SessionStore:
    """In-memory combined report store uniting Anthropometry + Exercise sessions (Block 110)."""

    def __init__(self) -> None:
        self.latest_anthropometry: Optional[AnthropometryResponse] = None
        self.exercise_sessions: List[ExerciseSessionSummary] = []
        self.http_analyzers: Dict[str, ExerciseAnalyzer] = {}

    def save_anthropometry(self, res: AnthropometryResponse) -> None:
        self.latest_anthropometry = res

    def add_exercise_session(self, summary: ExerciseSessionSummary) -> None:
        self.exercise_sessions.insert(0, summary)
        self.exercise_sessions = self.exercise_sessions[:25]

    def clear_exercises(self) -> None:
        self.exercise_sessions.clear()

    def get_http_analyzer(self, client_id: str, exercise: ExerciseType, reset: bool = False) -> ExerciseAnalyzer:
        if len(self.http_analyzers) > 200:
            self.http_analyzers.clear()
        an = self.http_analyzers.get(client_id)
        if an is None:
            an = ExerciseAnalyzer(exercise=exercise)
            self.http_analyzers[client_id] = an
        elif reset or an.exercise != exercise:
            an.reset(exercise=exercise)
        return an


store = SessionStore()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_landmark_dicts(
    raw_list: Optional[List[Dict[str, Any]]],
    w: int,
    h: int,
    force_scale_from_norm: bool = False,
) -> Optional[List[LandmarkPoint]]:
    if not raw_list:
        return None
    out: List[LandmarkPoint] = []
    for i, item in enumerate(raw_list):
        idx = int(item.get("index", i))
        x = float(item.get("x", 0.0))
        y = float(item.get("y", 0.0))
        if force_scale_from_norm:
            px = max(0.0, min(float(w), x * w))
            py = max(0.0, min(float(h), y * h))
        else:
            px = float(item.get("px", x * w))
            py = float(item.get("py", y * h))
        name = str(item.get("name", LANDMARK_NAMES[idx] if idx < len(LANDMARK_NAMES) else f"lm_{idx}"))
        out.append(
            LandmarkPoint(
                index=idx,
                name=name,
                x=x,
                y=y,
                z=float(item.get("z", 0.0)),
                visibility=float(item.get("visibility", 0.9)),
                px=px,
                py=py,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Pure Pillow/NumPy Realistic Dual-View Demo Subject (Zero cv2 dependency!)
# ---------------------------------------------------------------------------
def _generate_synthetic_demo_subject(
    height_cm: float = 176.0,
    weight_kg: float = 73.5,
    shoulder_w_cm: float = 44.0,
    shoulder_d_cm: float = 24.0,
    waist_w_cm: float = 30.0,
    waist_d_cm: float = 22.0,
    hip_w_cm: float = 35.5,
    hip_d_cm: float = 24.5,
) -> tuple[
    np.ndarray,
    np.ndarray,
    List[LandmarkPoint],
    List[LandmarkPoint],
    np.ndarray,
    np.ndarray,
]:
    h, w = 720, 480
    y_top = 64
    y_heel = 656
    span_px = float(y_heel - y_top)  # 592 px
    px_per_cm = span_px / height_cm
    cx = w // 2

    y_sh = int(y_top + 0.185 * span_px)
    y_wa = int(y_top + 0.390 * span_px)
    y_hp = int(y_top + 0.515 * span_px)
    y_kn = int(y_top + 0.745 * span_px)
    y_an = int(y_top + 0.945 * span_px)

    def _build_view(is_front: bool):
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        rows = np.linspace(20, 36, h, dtype=np.uint8)
        bg[:, :, 0] = rows[:, None]
        bg[:, :, 1] = rows[:, None] + 3
        bg[:, :, 2] = rows[:, None] + 8
        img_pil = Image.fromarray(bg, mode="RGB")
        bg_draw = ImageDraw.Draw(img_pil)
        for gx in range(0, w, 40):
            bg_draw.line([(gx, 0), (gx, h)], fill=(40, 44, 56), width=1)
        for gy in range(0, h, 40):
            bg_draw.line([(0, gy), (w, gy)], fill=(40, 44, 56), width=1)

        mask_pil = Image.new("L", (w, h), 0)
        md = ImageDraw.Draw(mask_pil)

        sw = int(round((shoulder_w_cm if is_front else shoulder_d_cm) * px_per_cm / 2.0))
        ww = int(round((waist_w_cm if is_front else waist_d_cm) * px_per_cm / 2.0))
        hw = int(round((hip_w_cm if is_front else hip_d_cm) * px_per_cm / 2.0))
        head_rx = int(round((7.8 if is_front else 9.5) * px_per_cm))
        head_ry = int(round(11.2 * px_per_cm))
        head_cy = y_top + head_ry
        neck_w = int(round(5.6 * px_per_cm))

        # Head + neck
        md.ellipse([(cx - head_rx, head_cy - head_ry), (cx + head_rx, head_cy + head_ry)], fill=255)
        md.rectangle([(cx - neck_w, head_cy + head_ry - 6), (cx + neck_w, y_sh)], fill=255)

        # Torso polygon
        torso_pts = [
            (cx - sw, y_sh - 6),
            (cx + sw, y_sh - 6),
            (cx + int(sw * 0.96), y_sh + 14),
            (cx + ww, y_wa),
            (cx + hw, y_hp),
            (cx + int(hw * 0.92), y_hp + 28),
            (cx - int(hw * 0.92), y_hp + 28),
            (cx - hw, y_hp),
            (cx - ww, y_wa),
            (cx - int(sw * 0.96), y_sh + 14),
        ]
        md.polygon(torso_pts, fill=255)

        if is_front:
            sh_l = (cx - int(sw * 0.85), y_sh + 4)
            sh_r = (cx + int(sw * 0.85), y_sh + 4)
            el_l = (cx - int(sw * 1.18), int(y_sh + 0.56 * (y_hp - y_sh)))
            el_r = (cx + int(sw * 1.18), int(y_sh + 0.56 * (y_hp - y_sh)))
            wr_l = (cx - int(sw * 1.38), y_hp + 16)
            wr_r = (cx + int(sw * 1.38), y_hp + 16)
            arm_t = max(12, int(round(4.4 * px_per_cm)))
            md.line([sh_l, el_l], fill=255, width=arm_t)
            md.line([el_l, wr_l], fill=255, width=int(arm_t * 0.82))
            md.line([sh_r, el_r], fill=255, width=arm_t)
            md.line([el_r, wr_r], fill=255, width=int(arm_t * 0.82))

            leg_off = int(hw * 0.44)
            thigh_t = max(18, int(round(7.6 * px_per_cm)))
            calf_t = max(14, int(round(5.4 * px_per_cm)))
            for sgn in (-1, 1):
                md.line([(cx + sgn * leg_off, y_hp + 14), (cx + sgn * int(leg_off * 0.95), y_kn)], fill=255, width=thigh_t)
                md.line([(cx + sgn * int(leg_off * 0.95), y_kn), (cx + sgn * int(leg_off * 0.92), y_heel - 8)], fill=255, width=calf_t)
                fx = cx + sgn * int(leg_off * 0.96)
                md.ellipse([(fx - 16, y_heel - 10), (fx + 16, y_heel + 2)], fill=255)
        else:
            thigh_t = max(20, int(round(8.2 * px_per_cm)))
            calf_t = max(15, int(round(5.6 * px_per_cm)))
            md.line([(cx, y_hp + 14), (cx + 4, y_kn)], fill=255, width=thigh_t)
            md.line([(cx + 4, y_kn), (cx - 2, y_heel - 8)], fill=255, width=calf_t)
            md.ellipse([(cx - 12, y_heel - 11), (cx + 36, y_heel + 3)], fill=255)

        mask = np.asarray(mask_pil, dtype=np.uint8)
        img = np.asarray(img_pil, dtype=np.uint8).copy()
        body_color = (176, 188, 206) if is_front else (164, 194, 182)
        img[mask > 127] = body_color
        # Crisp rim edge for high sharpness score
        edge_pil = mask_pil.filter(ImageFilter.FIND_EDGES)
        img[np.asarray(edge_pil) > 40] = (235, 242, 250)

        lms: List[LandmarkPoint] = []
        pts: Dict[int, tuple[float, float]] = {
            0: (cx if is_front else cx + head_rx * 0.7, head_cy),
            2: (cx - 8 if is_front else cx + head_rx * 0.4, head_cy - 6),
            5: (cx + 8 if is_front else cx + head_rx * 0.4, head_cy - 6),
            7: (cx - head_rx if is_front else cx, head_cy),
            8: (cx + head_rx if is_front else cx, head_cy),
            11: (cx - sw * 0.80 if is_front else cx, y_sh),
            12: (cx + sw * 0.80 if is_front else cx, y_sh),
            13: (cx - sw * 1.18 if is_front else cx - 4, y_sh + 0.56 * (y_hp - y_sh)),
            14: (cx + sw * 1.18 if is_front else cx - 4, y_sh + 0.56 * (y_hp - y_sh)),
            15: (cx - sw * 1.38 if is_front else cx + 2, y_hp + 16),
            16: (cx + sw * 1.38 if is_front else cx + 2, y_hp + 16),
            23: (cx - hw * 0.55 if is_front else cx, y_hp),
            24: (cx + hw * 0.55 if is_front else cx, y_hp),
            25: (cx - hw * 0.44 if is_front else cx + 4, y_kn),
            26: (cx + hw * 0.44 if is_front else cx + 4, y_kn),
            27: (cx - hw * 0.42 if is_front else cx - 2, y_an),
            28: (cx + hw * 0.42 if is_front else cx - 2, y_an),
            29: (cx - hw * 0.42 if is_front else cx - 10, y_heel),
            30: (cx + hw * 0.42 if is_front else cx - 10, y_heel),
            31: (cx - hw * 0.46 if is_front else cx + 28, y_heel),
            32: (cx + hw * 0.46 if is_front else cx + 28, y_heel),
        }
        for idx in range(33):
            px, py = pts.get(idx, (float(cx), float(y_wa)))
            vis = 0.94 if idx in pts else 0.72
            lms.append(
                LandmarkPoint(
                    index=idx,
                    name=LANDMARK_NAMES[idx],
                    x=px / w,
                    y=py / h,
                    z=0.0,
                    visibility=vis,
                    px=float(px),
                    py=float(py),
                )
            )
        return img, lms, mask

    f_img, f_lms, f_mask = _build_view(True)
    s_img, s_lms, s_mask = _build_view(False)
    return f_img, s_img, f_lms, s_lms, f_mask, s_mask


# ---------------------------------------------------------------------------
# Health & Architecture Metadata
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "system": "FitForm",
        "model_loaded": vision_engine.model_available,
        "ml_models_loaded": exercise_ml.ready,
        "ml_tasks": list(exercise_ml.models.keys()),
        "stereo_active": stereo_engine.valid,
        "has_anthropometry_report": store.latest_anthropometry is not None,
        "exercise_sessions_count": len(store.exercise_sessions),
    }


@app.get("/api/ml/metrics")
async def get_ml_metrics() -> Dict[str, Any]:
    return {
        "ready": exercise_ml.ready,
        "tasks": list(exercise_ml.models.keys()),
        "benchmarks": exercise_ml.metrics,
    }


@app.get("/api/architecture")
async def architecture_blocks() -> Dict[str, Any]:
    return {
        "figure": "Figure 1 - Overall FitForm System Arrangement",
        "blocks": [
            {"numeral": 100, "component": "Front-view image or front camera input", "optional": False},
            {"numeral": 101, "component": "Side-view image or side camera input", "optional": False},
            {"numeral": 102, "component": "Web interface for image capture and user data", "optional": False},
            {"numeral": 103, "component": "Python backend and image-processing unit", "optional": False},
            {"numeral": 104, "component": "Pose-landmark detection and body-segmentation unit", "optional": False},
            {"numeral": 105, "component": "Dual-view anthropometry measurement unit", "optional": False},
            {"numeral": 106, "component": "BMI and body-ratio calculation unit", "optional": False},
            {"numeral": 107, "component": "Intuitionistic fuzzy assessment unit", "optional": False},
            {"numeral": 108, "component": "Exercise angle, repetition and hold-time analysis unit", "optional": False},
            {"numeral": 109, "component": "Optional calibrated stereo reconstruction unit", "optional": True},
            {"numeral": 110, "component": "Combined result and report display unit", "optional": False},
        ],
    }


# ---------------------------------------------------------------------------
# Part 1: Dual-View Anthropometry + Indices + IFIS (Blocks 104-107)
# ---------------------------------------------------------------------------
@app.post("/api/anthropometry/analyze-extracted", response_model=AnthropometryResponse)
async def analyze_anthropometry_extracted(
    height_cm: float = Form(..., gt=80.0, lt=260.0),
    weight_kg: float = Form(..., gt=20.0, lt=350.0),
    sex: Literal["unspecified", "male", "female"] = Form("unspecified"),
    front_landmarks_json: str = Form(...),
    side_landmarks_json: str = Form(...),
    front_image: UploadFile = File(...),
    side_image: UploadFile = File(...),
    front_mask: UploadFile = File(...),
    side_mask: UploadFile = File(...),
) -> AnthropometryResponse:
    """Process client-extracted MediaPipe WebGL pose landmarks + silhouette masks (serverless-native!)."""
    try:
        front_rgb = decode_image_bytes(await front_image.read())
        side_rgb = decode_image_bytes(await side_image.read())
        fh, fw = front_rgb.shape[:2]
        sh, sw = side_rgb.shape[:2]
        f_mask = decode_mask_bytes(await front_mask.read(), (fw, fh))
        s_mask = decode_mask_bytes(await side_mask.read(), (sw, sh))
        f_lms = _parse_landmark_dicts(json.loads(front_landmarks_json), fw, fh, force_scale_from_norm=True) or []
        s_lms = _parse_landmark_dicts(json.loads(side_landmarks_json), sw, sh, force_scale_from_norm=True) or []
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid extracted payload: {exc}") from exc

    if not f_lms or not s_lms:
        raise HTTPException(status_code=422, detail="Full-body landmarks required for both front and side images.")

    return _run_anthropometry_pipeline(
        front_rgb=front_rgb,
        side_rgb=side_rgb,
        front_lms=f_lms,
        side_lms=s_lms,
        front_mask=f_mask,
        side_mask=s_mask,
        height_cm=height_cm,
        weight_kg=weight_kg,
        sex=sex,
    )


@app.post("/api/anthropometry/analyze", response_model=AnthropometryResponse)
async def analyze_anthropometry(
    height_cm: float = Form(..., gt=80.0, lt=260.0),
    weight_kg: float = Form(..., gt=20.0, lt=350.0),
    sex: Literal["unspecified", "male", "female"] = Form("unspecified"),
    front_image: UploadFile = File(...),
    side_image: UploadFile = File(...),
) -> AnthropometryResponse:
    """Process full-body front & side images via local Python MediaPipe (when installed)."""
    try:
        front_rgb = decode_image_bytes(await front_image.read())
        side_rgb = decode_image_bytes(await side_image.read())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        front_lms, front_mask = vision_engine.detect_pose_and_silhouette(front_rgb)
        side_lms, side_mask = vision_engine.detect_pose_and_silhouette(side_rgb)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Vision pipeline error: {exc}") from exc

    return _run_anthropometry_pipeline(
        front_rgb=front_rgb,
        side_rgb=side_rgb,
        front_lms=front_lms,
        side_lms=side_lms,
        front_mask=front_mask,
        side_mask=side_mask,
        height_cm=height_cm,
        weight_kg=weight_kg,
        sex=sex,
    )


@app.post("/api/anthropometry/demo", response_model=AnthropometryResponse)
async def analyze_anthropometry_demo(
    height_cm: float = Form(176.0, gt=80.0, lt=260.0),
    weight_kg: float = Form(73.5, gt=20.0, lt=350.0),
    sex: Literal["unspecified", "male", "female"] = Form("male"),
    profile: Literal["athletic", "balanced", "high_uncertainty"] = Form("athletic"),
) -> AnthropometryResponse:
    if profile == "athletic":
        f_img, s_img, f_lms, s_lms, f_mask, s_mask = _generate_synthetic_demo_subject(
            height_cm=height_cm, weight_kg=weight_kg,
            shoulder_w_cm=45.0, shoulder_d_cm=24.5,
            waist_w_cm=29.5, waist_d_cm=21.0,
            hip_w_cm=35.5, hip_d_cm=24.0,
        )
    elif profile == "balanced":
        f_img, s_img, f_lms, s_lms, f_mask, s_mask = _generate_synthetic_demo_subject(
            height_cm=height_cm, weight_kg=weight_kg,
            shoulder_w_cm=42.5, shoulder_d_cm=24.0,
            waist_w_cm=33.5, waist_d_cm=24.5,
            hip_w_cm=37.5, hip_d_cm=25.5,
        )
    else:
        f_img, s_img, f_lms, s_lms, f_mask, s_mask = _generate_synthetic_demo_subject(
            height_cm=height_cm, weight_kg=weight_kg,
            shoulder_w_cm=43.0, shoulder_d_cm=24.0,
            waist_w_cm=34.0, waist_d_cm=26.0,
            hip_w_cm=37.0, hip_d_cm=25.0,
        )
        f_img = np.asarray(
            Image.fromarray((f_img * 0.35).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6)),
            dtype=np.uint8,
        )
        s_img = np.asarray(
            Image.fromarray((s_img * 0.35).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6)),
            dtype=np.uint8,
        )
        for lm in f_lms + s_lms:
            lm.visibility = 0.32 if lm.index in (27, 28, 29, 30, 31, 32) else 0.44

    return _run_anthropometry_pipeline(
        front_rgb=f_img,
        side_rgb=s_img,
        front_lms=f_lms,
        side_lms=s_lms,
        front_mask=f_mask,
        side_mask=s_mask,
        height_cm=height_cm,
        weight_kg=weight_kg,
        sex=sex,
    )


def _run_anthropometry_pipeline(
    front_rgb: np.ndarray,
    side_rgb: np.ndarray,
    front_lms: List[LandmarkPoint],
    side_lms: List[LandmarkPoint],
    front_mask: np.ndarray,
    side_mask: np.ndarray,
    height_cm: float,
    weight_kg: float,
    sex: Literal["unspecified", "male", "female"],
) -> AnthropometryResponse:
    alpha_f, alpha_s, q_front, q_side, measurements, ann_f, ann_s, sil_f, sil_s = (
        compute_dual_view_anthropometry(
            front_bgr=front_rgb,
            side_bgr=side_rgb,
            front_landmarks=front_lms,
            side_landmarks=side_lms,
            front_mask_raw=front_mask,
            side_mask_raw=side_mask,
            height_cm=height_cm,
            render_images=True,
            weight_kg=weight_kg,
        )
    )

    indices = calculate_anthropometric_indices(
        height_cm=height_cm,
        weight_kg=weight_kg,
        shoulder_cm=measurements["shoulder"].circumference_cm,
        waist_cm=measurements["waist"].circumference_cm,
        hip_cm=measurements["hip"].circumference_cm,
        sex=sex,
    )

    ifis = evaluate_ifis(
        indices=indices,
        front_quality=q_front,
        side_quality=q_side,
        measurements=measurements,
        sex=sex,
    )

    resp = AnthropometryResponse(
        session_id=f"ANTH-{uuid.uuid4().hex[:8].upper()}",
        timestamp=_utc_now_iso(),
        height_cm=round(height_cm, 1),
        weight_kg=round(weight_kg, 1),
        sex=sex,
        alpha_front_cm_per_px=alpha_f,
        alpha_side_cm_per_px=alpha_s,
        front_quality=q_front,
        side_quality=q_side,
        measurements=measurements,
        indices=indices,
        ifis=ifis,
        annotated_front_b64=ann_f,
        annotated_side_b64=ann_s,
        silhouette_front_b64=sil_f,
        silhouette_side_b64=sil_s,
    )
    store.save_anthropometry(resp)
    return resp


# ---------------------------------------------------------------------------
# Part 3: Optional Calibrated Stereo 3D Reconstruction (Block 109)
# ---------------------------------------------------------------------------
@app.get("/api/stereo/status", response_model=StereoValidationResponse)
async def get_stereo_status() -> StereoValidationResponse:
    return stereo_engine.status()


@app.get("/api/stereo/sample-config", response_model=StereoCalibrationConfig)
async def get_sample_stereo_config(width: int = 640, height: int = 480) -> StereoCalibrationConfig:
    return make_sample_orthogonal_calibration(width=width, height=height)


@app.post("/api/stereo/configure", response_model=StereoValidationResponse)
async def configure_stereo(cfg: StereoCalibrationConfig) -> StereoValidationResponse:
    return stereo_engine.load_and_validate(cfg)


@app.post("/api/stereo/load-sample", response_model=StereoValidationResponse)
async def load_sample_stereo(width: int = 640, height: int = 480) -> StereoValidationResponse:
    cfg = make_sample_orthogonal_calibration(width=width, height=height)
    return stereo_engine.load_and_validate(cfg)


@app.post("/api/stereo/clear", response_model=StereoValidationResponse)
async def clear_stereo() -> StereoValidationResponse:
    return stereo_engine.clear()


@app.post("/api/stereo/demo-triangulate")
async def demo_stereo_triangulate(exercise: ExerciseType = "squat", phase_t: float = 0.5) -> Dict[str, Any]:
    if not stereo_engine.valid or stereo_engine.config is None:
        return {
            "active": False,
            "reason": "Stereo calibration is not active. Load a valid calibration file or sample rig first.",
        }

    flex = 0.5 * (1.0 - math.cos(2.0 * math.pi * phase_t))
    if exercise in ("squat", "lunge"):
        drop = 38.0 * flex
        knee_fwd = 26.0 * flex
        hip_back = -18.0 * flex
        lunge_split = 32.0 if exercise == "lunge" else 0.0
        pts3d = {
            0: (0.0, -76.0 + drop, 200.0),
            11: (-18.0, -52.0 + drop, 200.0 + hip_back * 0.4),
            12: (18.0, -52.0 + drop, 200.0 + hip_back * 0.4),
            13: (-24.0, -24.0 + drop, 194.0),
            14: (24.0, -24.0 + drop, 194.0),
            15: (-22.0, -10.0 + drop, 178.0),
            16: (22.0, -10.0 + drop, 178.0),
            23: (-13.0, 0.0 + drop, 200.0 + hip_back),
            24: (13.0, 0.0 + drop, 200.0 + hip_back),
            25: (-14.0, 44.0 + drop * 0.2, 200.0 - knee_fwd - lunge_split * 0.5),
            26: (14.0, 44.0 + drop * 0.4, 200.0 - knee_fwd + lunge_split * 0.5),
            27: (-14.0, 88.0, 200.0 - lunge_split),
            28: (14.0, 88.0, 200.0 + lunge_split),
            29: (-14.0, 92.0, 205.0 - lunge_split),
            30: (14.0, 92.0, 205.0 + lunge_split),
        }
    elif exercise == "plank":
        pts3d = {
            0: (0.0, 48.0, 128.0),
            11: (-18.0, 52.0, 146.0),
            12: (18.0, 52.0, 146.0),
            13: (-18.0, 82.0, 146.0),
            14: (18.0, 82.0, 146.0),
            15: (-16.0, 84.0, 124.0),
            16: (16.0, 84.0, 124.0),
            23: (-13.0, 56.0, 206.0),
            24: (13.0, 56.0, 206.0),
            25: (-13.0, 62.0, 250.0),
            26: (13.0, 62.0, 250.0),
            27: (-13.0, 70.0, 292.0),
            28: (13.0, 70.0, 292.0),
            29: (-13.0, 72.0, 298.0),
            30: (13.0, 72.0, 298.0),
        }
    else:
        curl_rad = math.radians(15.0 + 135.0 * flex)
        pts3d = {
            0: (0.0, -76.0, 200.0),
            11: (-19.0, -52.0, 200.0),
            12: (19.0, -52.0, 200.0),
            13: (-22.0, -20.0, 200.0),
            14: (22.0, -20.0, 200.0),
            15: (-22.0, -20.0 + 28.0 * math.cos(curl_rad), 200.0 - 28.0 * math.sin(curl_rad)),
            16: (22.0, -20.0 + 28.0 * math.cos(curl_rad), 200.0 - 28.0 * math.sin(curl_rad)),
            23: (-13.0, 0.0, 200.0),
            24: (13.0, 0.0, 200.0),
            25: (-13.0, 44.0, 200.0),
            26: (13.0, 44.0, 200.0),
            27: (-13.0, 88.0, 200.0),
            28: (13.0, 88.0, 200.0),
            29: (-13.0, 92.0, 204.0),
            30: (13.0, 92.0, 204.0),
        }

    idxs = sorted(pts3d.keys())
    arr3 = np.array([pts3d[i] for i in idxs], dtype=np.float64)
    p1, p2 = stereo_engine.project_pair(arr3)

    fw, fh = stereo_engine.config.camera_front.width, stereo_engine.config.camera_front.height
    sw, sh = stereo_engine.config.camera_side.width, stereo_engine.config.camera_side.height

    front_lms = [
        LandmarkPoint(
            index=i, name=LANDMARK_NAMES[i],
            x=float(p1[k, 0] / fw), y=float(p1[k, 1] / fh), z=0.0,
            visibility=0.98, px=float(p1[k, 0]), py=float(p1[k, 1]),
        )
        for k, i in enumerate(idxs)
    ]
    side_lms = [
        LandmarkPoint(
            index=i, name=LANDMARK_NAMES[i],
            x=float(p2[k, 0] / sw), y=float(p2[k, 1] / sh), z=0.0,
            visibility=0.98, px=float(p2[k, 0]), py=float(p2[k, 1]),
        )
        for k, i in enumerate(idxs)
    ]
    return stereo_engine.triangulate_landmarks(
        front_landmarks=front_lms,
        side_landmarks=side_lms,
        front_size=(fw, fh),
        side_size=(sw, sh),
        exercise=exercise,
    )


# ---------------------------------------------------------------------------
# Part 2: Live Exercise Monitoring (WebSocket + HTTP Serverless Fallback)
# ---------------------------------------------------------------------------
class ExerciseStepPayload(BaseModel):
    client_id: str
    exercise: ExerciseType = "squat"
    reset: bool = False
    side_landmarks: Optional[List[Dict[str, Any]]] = None
    side_world_landmarks: Optional[List[Dict[str, Any]]] = None
    front_landmarks: Optional[List[Dict[str, Any]]] = None
    side_width: int = 640
    side_height: int = 480
    front_width: int = 640
    front_height: int = 480
    timestamp: Optional[float] = None


@app.post("/api/exercise/step")
async def exercise_http_step(payload: ExerciseStepPayload) -> Dict[str, Any]:
    """HTTP fallback step endpoint for proxies or environments where WebSockets drop."""
    analyzer = store.get_http_analyzer(payload.client_id, payload.exercise, reset=payload.reset)
    side_lms = _parse_landmark_dicts(payload.side_landmarks, payload.side_width, payload.side_height)
    side_world = _parse_landmark_dicts(payload.side_world_landmarks, 1, 1)
    front_lms = _parse_landmark_dicts(payload.front_landmarks, payload.front_width, payload.front_height)

    stereo_3d = None
    if stereo_engine.valid and side_lms and front_lms:
        stereo_3d = stereo_engine.triangulate_landmarks(
            front_landmarks=front_lms,
            side_landmarks=side_lms,
            front_size=(payload.front_width, payload.front_height),
            side_size=(payload.side_width, payload.side_height),
            exercise=analyzer.exercise,
        )

    res = analyzer.process_frame(
        side_landmarks=side_lms,
        front_landmarks=front_lms,
        timestamp=payload.timestamp if payload.timestamp is not None else time.monotonic(),
        stereo_3d=stereo_3d,
        side_world_landmarks=side_world,
    )
    return res.model_dump()


@app.websocket("/ws/exercise")
async def websocket_exercise(ws: WebSocket) -> None:
    await ws.accept()
    analyzer = ExerciseAnalyzer(exercise="squat")
    stereo_used_in_session = False

    try:
        while True:
            raw_text = await ws.receive_text()
            msg = json.loads(raw_text)
            mtype = msg.get("type", "frame")

            if mtype == "config":
                ex = msg.get("exercise", "squat")
                if ex not in ("squat", "pushup", "bicep_curl", "lunge", "plank"):
                    await ws.send_json({"type": "error", "detail": f"Unknown exercise: {ex}"})
                    continue
                analyzer.reset(exercise=ex)
                stereo_used_in_session = False
                await ws.send_json({"type": "configured", "exercise": ex, "stereo_active": stereo_engine.valid})
                continue

            if mtype == "reset":
                analyzer.reset()
                stereo_used_in_session = False
                await ws.send_json({"type": "reset_ok", "exercise": analyzer.exercise})
                continue

            if mtype == "save_session":
                summary = ExerciseSessionSummary(
                    session_id=f"EX-{uuid.uuid4().hex[:8].upper()}",
                    timestamp=_utc_now_iso(),
                    exercise=analyzer.exercise,
                    mode="dual_view" if stereo_used_in_session else "live_camera",
                    rep_count=None if analyzer.exercise == "plank" else analyzer.rep_count,
                    hold_duration_sec=round(analyzer.hold_duration_sec, 2),
                    best_hold_sec=round(analyzer.best_hold_sec, 2),
                    min_angle_deg=analyzer.min_angle_seen,
                    max_angle_deg=analyzer.max_angle_seen,
                    stereo_3d_used=stereo_used_in_session,
                    notes=[
                        "Time-based hold assessment (no repetition counter)."
                        if analyzer.exercise == "plank"
                        else f"Completed {analyzer.rep_count} tracked repetition(s)."
                    ],
                )
                store.add_exercise_session(summary)
                await ws.send_json({"type": "session_saved", "session": summary.model_dump()})
                continue

            if mtype == "frame":
                side_b64 = msg.get("side_frame")
                front_b64 = msg.get("front_frame")
                side_lms = None
                front_lms = None
                side_size = (0, 0)
                front_size = (0, 0)

                if side_b64:
                    side_img = decode_base64_frame(side_b64)
                    side_size = (side_img.shape[1], side_img.shape[0])
                    side_lms = vision_engine.detect_pose_fast(side_img)
                if front_b64:
                    front_img = decode_base64_frame(front_b64)
                    front_size = (front_img.shape[1], front_img.shape[0])
                    front_lms = vision_engine.detect_pose_fast(front_img)

                stereo_3d = None
                if stereo_engine.valid and side_lms and front_lms:
                    stereo_3d = stereo_engine.triangulate_landmarks(
                        front_landmarks=front_lms,
                        side_landmarks=side_lms,
                        front_size=front_size,
                        side_size=side_size,
                        exercise=analyzer.exercise,
                    )
                    if stereo_3d.get("active"):
                        stereo_used_in_session = True

                result = analyzer.process_frame(
                    side_landmarks=side_lms,
                    front_landmarks=front_lms,
                    timestamp=time.monotonic(),
                    stereo_3d=stereo_3d,
                )
                await ws.send_json({"type": "analysis", "data": result.model_dump()})
                continue

            if mtype == "landmarks":
                fw = int(msg.get("front_width", 640))
                fh = int(msg.get("front_height", 480))
                sw = int(msg.get("side_width", 640))
                sh = int(msg.get("side_height", 480))
                side_lms = _parse_landmark_dicts(msg.get("side_landmarks"), sw, sh)
                side_world = _parse_landmark_dicts(msg.get("side_world_landmarks"), 1, 1)
                front_lms = _parse_landmark_dicts(msg.get("front_landmarks"), fw, fh)
                ts = msg.get("timestamp")
                stereo_3d = None
                if stereo_engine.valid and side_lms and front_lms:
                    stereo_3d = stereo_engine.triangulate_landmarks(
                        front_landmarks=front_lms,
                        side_landmarks=side_lms,
                        front_size=(fw, fh),
                        side_size=(sw, sh),
                        exercise=analyzer.exercise,
                    )
                    if stereo_3d.get("active"):
                        stereo_used_in_session = True

                result = analyzer.process_frame(
                    side_landmarks=side_lms,
                    front_landmarks=front_lms,
                    timestamp=float(ts) if ts is not None else time.monotonic(),
                    stereo_3d=stereo_3d,
                    side_world_landmarks=side_world,
                )
                await ws.send_json({"type": "analysis", "data": result.model_dump()})

    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass


@app.post("/api/exercise/sessions", response_model=ExerciseSessionSummary)
async def log_exercise_session(summary: ExerciseSessionSummary) -> ExerciseSessionSummary:
    if summary.exercise == "plank":
        summary.rep_count = None
    store.add_exercise_session(summary)
    return summary


# ---------------------------------------------------------------------------
# Block 110: Combined Result and Report Display Unit
# ---------------------------------------------------------------------------
@app.get("/api/report/combined", response_model=CombinedReport)
async def get_combined_report() -> CombinedReport:
    return CombinedReport(
        report_id=f"FITFORM-{uuid.uuid4().hex[:8].upper()}",
        generated_at=_utc_now_iso(),
        anthropometry=store.latest_anthropometry,
        exercise_sessions=store.exercise_sessions,
        stereo_status=stereo_engine.status(),
        disclaimer=DISCLAIMER_TEXT,
    )


@app.delete("/api/report/exercises")
async def clear_exercise_sessions() -> JSONResponse:
    store.clear_exercises()
    return JSONResponse({"cleared": True})


# ---------------------------------------------------------------------------
# Frontend Multi-Page Hosting & Local MediaPipe Models (Block 102)
# ---------------------------------------------------------------------------
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
if MODELS_DIR.exists():
    app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36">'
    '<rect width="36" height="36" rx="8" fill="#050507"/>'
    '<ellipse cx="18" cy="18" rx="11" ry="6" fill="none" stroke="#d4ff00" stroke-width="2.4"/>'
    '<circle cx="18" cy="18" r="3" fill="#00f0ff"/></svg>'
)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(content=FAVICON_SVG, media_type="image/svg+xml")


def _serve_page(filename: str) -> FileResponse:
    page_path = FRONTEND_DIR / filename
    if not page_path.exists():
        raise HTTPException(status_code=404, detail=f"Page {filename} not found.")
    return FileResponse(str(page_path))


@app.get("/")
async def serve_landing() -> FileResponse:
    return _serve_page("index.html")


@app.get("/workout")
async def serve_workout() -> FileResponse:
    return _serve_page("workout.html")


@app.get("/scan")
async def serve_scan() -> FileResponse:
    return _serve_page("scan.html")


@app.get("/report")
async def serve_report() -> FileResponse:
    return _serve_page("report.html")
