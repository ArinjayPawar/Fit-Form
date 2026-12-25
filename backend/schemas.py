"""Pydantic schemas for FitForm API requests, responses, and combined reports."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class LandmarkPoint(BaseModel):
    index: int
    name: str
    x: float  # normalized [0, 1]
    y: float  # normalized [0, 1]
    z: float = 0.0
    visibility: float = 0.0
    px: float = 0.0
    py: float = 0.0


class ImageQualityReport(BaseModel):
    view: Literal["front", "side"]
    width: int
    height: int
    blur_score: float
    brightness_score: float
    mask_coverage: float
    clipped_edges: List[str] = Field(default_factory=list)
    landmark_visibility: float
    span_px: float
    y_top_px: float
    y_heel_px: float
    scale_cm_per_px: float
    quality_score: float
    warnings: List[str] = Field(default_factory=list)


class ScanlineMeasurement(BaseModel):
    region: Literal["shoulder", "waist", "hip"]
    front_y_px: int
    side_y_px: int
    front_x_start: int
    front_x_end: int
    side_x_start: int
    side_x_end: int
    front_width_px: float
    side_depth_px: float
    front_width_cm: float
    side_depth_cm: float
    semi_axis_a_cm: float
    semi_axis_b_cm: float
    circumference_cm: float
    circumference_in: float
    aspect_ratio_b_over_a: float
    arm_isolation_applied: bool = False


class IndexEvaluation(BaseModel):
    code: str
    name: str
    value: float
    unit: str
    category: str
    reference_range: str
    formula_note: str


class AnthropometricIndices(BaseModel):
    bmi: IndexEvaluation
    whr: IndexEvaluation
    whtr: IndexEvaluation
    absi: IndexEvaluation
    v_taper: IndexEvaluation
    disclaimer: str


class IFISTriplet(BaseModel):
    metric: str
    label: str
    value: float
    mu: float = Field(ge=0.0, le=1.0)
    nu: float = Field(ge=0.0, le=1.0)
    pi: float = Field(ge=0.0, le=1.0)
    score: float
    accuracy: float
    interpretation: str


class IFISAssessment(BaseModel):
    triplets: List[IFISTriplet]
    aggregate_mu: float
    aggregate_nu: float
    aggregate_pi: float
    atanassov_score: float
    accuracy_degree: float
    fitness_index: float
    confidence_percent: float
    classification: str
    low_confidence_flag: bool
    recapture_recommended: bool
    uncertainty_factors: List[str] = Field(default_factory=list)
    summary: str
    disclaimer: str


class AnthropometryResponse(BaseModel):
    session_id: str
    timestamp: str
    height_cm: float
    weight_kg: float
    sex: Literal["unspecified", "male", "female"] = "unspecified"
    alpha_front_cm_per_px: float
    alpha_side_cm_per_px: float
    front_quality: ImageQualityReport
    side_quality: ImageQualityReport
    measurements: Dict[str, ScanlineMeasurement]
    indices: AnthropometricIndices
    ifis: IFISAssessment
    annotated_front_b64: Optional[str] = None
    annotated_side_b64: Optional[str] = None
    silhouette_front_b64: Optional[str] = None
    silhouette_side_b64: Optional[str] = None


class ExerciseFrameResult(BaseModel):
    exercise: Literal["squat", "pushup", "bicep_curl", "lunge", "plank"]
    mode: Literal["single_view", "dual_view"]
    is_plank: bool
    primary_angle_deg: Optional[float] = None
    secondary_angle_deg: Optional[float] = None
    left_angle_deg: Optional[float] = None
    right_angle_deg: Optional[float] = None
    alignment_angle_deg: Optional[float] = None
    phase: str
    rep_count: Optional[int] = None  # Strictly None for plank
    left_rep_count: Optional[int] = None
    right_rep_count: Optional[int] = None
    hold_duration_sec: float = 0.0
    best_hold_sec: float = 0.0
    plank_aligned: bool = False
    form_status: Literal["optimal", "caution", "warning", "idle"]
    form_score: int = 100
    ml_stage: Optional[str] = None
    ml_form_class: Optional[str] = None
    ml_confidence: Optional[float] = None
    angle_source: Literal["2d", "3d_world", "stereo_3d"] = "2d"
    feedback: List[str] = Field(default_factory=list)
    front_coronal_feedback: List[str] = Field(default_factory=list)
    pose_detected_side: bool = False
    pose_detected_front: bool = False
    avg_visibility: float = 0.0
    side_landmarks: List[Dict[str, Any]] = Field(default_factory=list)
    front_landmarks: List[Dict[str, Any]] = Field(default_factory=list)
    stereo_3d: Optional[Dict[str, Any]] = None


class StereoCameraIntrinsics(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    camera_matrix: List[List[float]]
    dist_coeffs: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])


class StereoExtrinsics(BaseModel):
    R: List[List[float]]
    T: List[float]


class StereoCalibrationConfig(BaseModel):
    name: str = "Custom Stereo Rig"
    units: Literal["cm", "m"] = "cm"
    camera_front: StereoCameraIntrinsics
    camera_side: StereoCameraIntrinsics
    extrinsics: StereoExtrinsics


class StereoValidationResponse(BaseModel):
    valid: bool
    active: bool
    name: Optional[str] = None
    baseline: Optional[float] = None
    units: str = "cm"
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    fallback_mode: str = "2D Exercise Analysis"


class ExerciseSessionSummary(BaseModel):
    session_id: str
    timestamp: str
    exercise: str
    mode: str
    rep_count: Optional[int] = None
    hold_duration_sec: float = 0.0
    best_hold_sec: float = 0.0
    min_angle_deg: Optional[float] = None
    max_angle_deg: Optional[float] = None
    stereo_3d_used: bool = False
    notes: List[str] = Field(default_factory=list)


class CombinedReport(BaseModel):
    report_id: str
    generated_at: str
    system_title: str = "FitForm: Integrated Dual-View Anthropometry and Fitness Assessment System"
    anthropometry: Optional[AnthropometryResponse] = None
    exercise_sessions: List[ExerciseSessionSummary] = Field(default_factory=list)
    stereo_status: StereoValidationResponse
    disclaimer: str
