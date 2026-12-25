"""Block 108: Hybrid Physics + Trained ML Exercise Analysis & Plank Hold Unit.

Implements Section 9.6 and Algorithm 1 Steps 7-11 of FitForm, upgraded with:
- Exact vector joint-angle equation:
      theta = arccos[(BA . BC) / (|BA| * |BC|)]
- Adaptive One-Euro Filter (low jitter at rest, near-zero lag during fast reps)
- 3D World Landmark (pose_world_landmarks) perspective-invariant angle fusion
- Pure-NumPy trained MLP classifiers (95,000+ real MediaPipe exercise frames) for:
    1. Squat       — knee angle + squat_stage ML + torso lean + coronal knee valgus
    2. Push-up     — elbow angle + pushup_stage ML + plank_form ML body-line check
    3. Bicep curl  — elbow angle + bicep_form ML lean-back/swing detector
    4. Lunge       — BOTH left & right knee angles + lunge_stage ML + lunge_err ML (knee-over-toe)
    5. Plank       — shoulder-hip-ankle line + plank_form ML (Correct/Sag/Pike) + hold duration
                     (STRICTLY NO REPETITION COUNTER — rep_count is always None)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from backend.modules.exercise_ml import exercise_ml
from backend.schemas import ExerciseFrameResult, LandmarkPoint

ExerciseType = Literal["squat", "pushup", "bicep_curl", "lunge", "plank"]


def compute_joint_angle(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
) -> float:
    """Compute interior angle (degrees) at vertex B formed by vectors BA and BC."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    vc = np.asarray(c, dtype=np.float64)
    ba = va - vb
    bc = vc - vb
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


class OneEuroFilter:
    """Adaptive velocity-aware low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(self, min_cutoff: float = 1.6, beta: float = 0.015, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-3))

    def filter(self, x: float, dt: float) -> float:
        if self._x_prev is None or dt <= 0.0:
            self._x_prev = x
            self._dx_prev = 0.0
            return x
        dx = (x - self._x_prev) / max(dt, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


def _pt2(lm: LandmarkPoint) -> Tuple[float, float]:
    return (lm.px, lm.py) if (lm.px != 0.0 or lm.py != 0.0) else (lm.x, lm.y)


def _pt3(lm: LandmarkPoint) -> Tuple[float, float, float]:
    return (lm.x, lm.y, lm.z)


def _select_best_side(
    lm_map: Dict[int, LandmarkPoint],
    left_ids: Tuple[int, int, int],
    right_ids: Tuple[int, int, int],
) -> Optional[Tuple[str, Tuple[int, int, int], float]]:
    l_ok = all(i in lm_map for i in left_ids)
    r_ok = all(i in lm_map for i in right_ids)
    l_vis = sum(lm_map[i].visibility for i in left_ids) / 3.0 if l_ok else -1.0
    r_vis = sum(lm_map[i].visibility for i in right_ids) / 3.0 if r_ok else -1.0
    if max(l_vis, r_vis) < 0.25:
        return None
    if l_vis >= r_vis:
        return ("left", left_ids, l_vis)
    return ("right", right_ids, r_vis)


def _fused_angle(
    lm_map: Dict[int, LandmarkPoint],
    world_map: Optional[Dict[int, LandmarkPoint]],
    ids: Tuple[int, int, int],
) -> Tuple[float, Literal["2d", "3d_world"]]:
    """Compute perspective-invariant angle blending 3D world landmarks when available."""
    a, b, c = ids
    ang2d = compute_joint_angle(_pt2(lm_map[a]), _pt2(lm_map[b]), _pt2(lm_map[c]))
    if world_map and all(i in world_map for i in ids):
        ang3d = compute_joint_angle(_pt3(world_map[a]), _pt3(world_map[b]), _pt3(world_map[c]))
        if 10.0 <= ang3d <= 180.0:
            return 0.65 * ang3d + 0.35 * ang2d, "3d_world"
    return ang2d, "2d"


def _signed_hip_offset(
    shoulder: Tuple[float, float],
    hip: Tuple[float, float],
    ankle: Tuple[float, float],
) -> float:
    sx, sy = shoulder
    hx, hy = hip
    ax, ay = ankle
    dx = ax - sx
    dy = ay - sy
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 0.0
    if abs(dx) > 1e-6:
        t = (hx - sx) / dx
        y_line = sy + t * dy
        return (hy - y_line) / length
    return 0.0


def _horizontal_tilt_deg(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    dx = abs(p2[0] - p1[0])
    dy = abs(p2[1] - p1[1])
    if dx < 1e-8 and dy < 1e-8:
        return 90.0
    return math.degrees(math.atan2(dy, dx))


def _vertical_tilt_deg(p_top: Tuple[float, float], p_bot: Tuple[float, float]) -> float:
    dx = abs(p_top[0] - p_bot[0])
    dy = abs(p_bot[1] - p_top[1])
    if dx < 1e-8 and dy < 1e-8:
        return 0.0
    return math.degrees(math.atan2(dx, dy))


@dataclass
class ExerciseAnalyzer:
    """Stateful real-time Hybrid Physics + Trained ML analyzer (Block 108)."""

    exercise: ExerciseType = "squat"
    smoothing_alpha: float = 0.65  # 1.0 = exact raw passthrough for deterministic unit tests

    # Dynamic rep-tracking state (unused for plank)
    phase: str = "READY"
    rep_count: int = 0
    left_rep_count: int = 0
    right_rep_count: int = 0
    _reached_bottom: bool = False
    _bottom_streak: int = 0
    _active_lunge_leg: Optional[str] = None

    # Adaptive One-Euro filters for smooth, low-lag kinematics
    _f_primary: OneEuroFilter = field(default_factory=OneEuroFilter)
    _f_left: OneEuroFilter = field(default_factory=OneEuroFilter)
    _f_right: OneEuroFilter = field(default_factory=OneEuroFilter)
    _f_align: OneEuroFilter = field(default_factory=OneEuroFilter)

    # Plank hold-time state (time-based ONLY)
    hold_duration_sec: float = 0.0
    current_streak_sec: float = 0.0
    best_hold_sec: float = 0.0
    _was_plank_aligned: bool = False
    _last_timestamp: Optional[float] = None

    # Session extrema
    min_angle_seen: Optional[float] = None
    max_angle_seen: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def reset(self, exercise: Optional[ExerciseType] = None) -> None:
        if exercise is not None:
            self.exercise = exercise
        self.phase = "READY"
        self.rep_count = 0
        self.left_rep_count = 0
        self.right_rep_count = 0
        self._reached_bottom = False
        self._bottom_streak = 0
        self._active_lunge_leg = None
        self._f_primary.reset()
        self._f_left.reset()
        self._f_right.reset()
        self._f_align.reset()
        self.hold_duration_sec = 0.0
        self.current_streak_sec = 0.0
        self.best_hold_sec = 0.0
        self._was_plank_aligned = False
        self._last_timestamp = None
        self.min_angle_seen = None
        self.max_angle_seen = None
        self.notes = []

    def _filter_val(self, flt: OneEuroFilter, raw: float, dt: float) -> float:
        if self.smoothing_alpha >= 0.999:
            return raw
        return flt.filter(raw, dt if dt > 0 else 1.0 / 30.0)

    @property
    def _min_bottom_dwell(self) -> int:
        # 2-frame hysteresis in live camera mode eliminates 1-frame outlier ghost reps
        return 1 if self.smoothing_alpha >= 0.999 else 2

    def _record_extrema(self, angle: float) -> None:
        if self.min_angle_seen is None or angle < self.min_angle_seen:
            self.min_angle_seen = round(angle, 1)
        if self.max_angle_seen is None or angle > self.max_angle_seen:
            self.max_angle_seen = round(angle, 1)

    def _analyze_front_coronal(
        self, front_landmarks: Optional[List[LandmarkPoint]]
    ) -> List[str]:
        if not front_landmarks:
            return []
        fmap = {lm.index: lm for lm in front_landmarks}
        cues: List[str] = []

        if 11 in fmap and 12 in fmap and fmap[11].visibility > 0.4 and fmap[12].visibility > 0.4:
            sh_w = max(abs(fmap[11].px - fmap[12].px), 1.0)
            sh_dy = abs(fmap[11].py - fmap[12].py)
            if sh_dy / sh_w > 0.16:
                cues.append("Front Cam: Level your shoulders — lateral tilt detected.")

        if self.exercise in ("squat", "lunge"):
            if all(i in fmap and fmap[i].visibility > 0.4 for i in (25, 26, 27, 28)):
                knee_dx = abs(fmap[25].px - fmap[26].px)
                ankle_dx = max(abs(fmap[27].px - fmap[28].px), 1.0)
                if knee_dx < 0.72 * ankle_dx:
                    cues.append("Front Cam: Knee valgus detected — drive knees outward over toes.")
        return cues

    def process_frame(
        self,
        side_landmarks: Optional[List[LandmarkPoint]],
        front_landmarks: Optional[List[LandmarkPoint]] = None,
        timestamp: Optional[float] = None,
        stereo_3d: Optional[Dict[str, object]] = None,
        side_world_landmarks: Optional[List[LandmarkPoint]] = None,
    ) -> ExerciseFrameResult:
        now = timestamp if timestamp is not None else time.monotonic()
        dt = 0.0
        if self._last_timestamp is not None:
            raw_dt = now - self._last_timestamp
            dt = max(0.0, min(raw_dt, 0.5))
        self._last_timestamp = now

        active_lms = side_landmarks if side_landmarks else front_landmarks
        mode: Literal["single_view", "dual_view"] = (
            "dual_view" if (side_landmarks is not None and front_landmarks is not None) else "single_view"
        )
        is_plank = self.exercise == "plank"

        front_cues = (
            self._analyze_front_coronal(front_landmarks)
            if (side_landmarks and front_landmarks)
            else []
        )

        if not active_lms:
            self.current_streak_sec = 0.0
            self._was_plank_aligned = False
            self._bottom_streak = 0
            return ExerciseFrameResult(
                exercise=self.exercise,
                mode=mode,
                is_plank=is_plank,
                phase="NO POSE DETECTED",
                rep_count=None if is_plank else self.rep_count,
                left_rep_count=self.left_rep_count if self.exercise == "lunge" else None,
                right_rep_count=self.right_rep_count if self.exercise == "lunge" else None,
                hold_duration_sec=round(self.hold_duration_sec, 2),
                best_hold_sec=round(self.best_hold_sec, 2),
                plank_aligned=False,
                form_status="idle",
                form_score=0,
                feedback=["Step fully into frame so key joints are clearly visible."],
                front_coronal_feedback=front_cues,
                pose_detected_side=bool(side_landmarks),
                pose_detected_front=bool(front_landmarks),
                avg_visibility=0.0,
                stereo_3d=stereo_3d,
            )

        lm_map = {lm.index: lm for lm in active_lms}
        world_map = {lm.index: lm for lm in side_world_landmarks} if side_world_landmarks else None

        if self.exercise == "squat":
            return self._eval_squat(lm_map, world_map, dt, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        if self.exercise == "pushup":
            return self._eval_pushup(lm_map, world_map, dt, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        if self.exercise == "bicep_curl":
            return self._eval_bicep_curl(lm_map, world_map, dt, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        if self.exercise == "lunge":
            return self._eval_lunge(lm_map, world_map, dt, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        return self._eval_plank(lm_map, world_map, dt, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)

    def _serialize_lms(self, lms: Optional[List[LandmarkPoint]]) -> List[Dict[str, object]]:
        if not lms:
            return []
        return [
            {
                "index": lm.index,
                "name": lm.name,
                "x": round(lm.x, 4),
                "y": round(lm.y, 4),
                "visibility": round(lm.visibility, 3),
            }
            for lm in lms
        ]

    # ------------------------------------------------------------------
    # 1. SQUAT (3D/2D Knee Angle + Trained squat_stage MLP)
    # ------------------------------------------------------------------
    def _eval_squat(
        self, lm_map, world_map, dt, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (23, 25, 27), (24, 26, 28))
        if sel is None:
            return self._missing_joints_result("Hip, knee, and ankle must be visible for squat analysis.", mode, front_cues, side_lms, front_lms, stereo_3d)

        side_name, triplet, vis = sel
        hip_i = triplet[0]
        raw_angle, ang_src = _fused_angle(lm_map, world_map, triplet)
        angle = self._filter_val(self._f_primary, raw_angle, dt)
        self._record_extrema(angle)

        # Run trained squat_stage neural classifier (when full landmarks available)
        ml_stage = None
        ml_conf = None
        p_down = 0.0
        if len(lm_map) >= 7:
            ml_pred = exercise_ml.predict("squat_stage", lm_map)
            if ml_pred:
                ml_stage, ml_conf, probs = ml_pred
                p_down = probs.get("down", 0.0)

        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"
        score = 100

        sh_i = 11 if side_name == "left" else 12
        if sh_i in lm_map and lm_map[sh_i].visibility > 0.35:
            lean = _vertical_tilt_deg(_pt2(lm_map[sh_i]), _pt2(lm_map[hip_i]))
            if lean > 45.0:
                feedback.append(f"Excessive forward torso lean ({lean:.0f}°); keep chest proud.")
                status = "caution"
                score -= 18

        is_bottom = (angle <= 105.0) or (angle <= 114.0 and p_down >= 0.82)
        if is_bottom:
            self._bottom_streak += 1
            if self._bottom_streak >= self._min_bottom_dwell:
                self._reached_bottom = True
            self.phase = "BOTTOM (PARALLEL)"
            feedback.append("Solid squat depth locked — drive upward through midfoot!")
        elif angle >= 152.0:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.rep_count += 1
                self._reached_bottom = False
                self.phase = "REP COMPLETE (UP)"
                feedback.append(f"Rep #{self.rep_count} locked in! Clean lockout.")
            else:
                self.phase = "UP (STANDING)"
                if not feedback:
                    feedback.append("Standing ready — brace core and descend with control.")
        else:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.phase = "ASCENDING"
                if not feedback:
                    feedback.append("Drive hips up to full standing lockout.")
            else:
                self.phase = "DESCENDING"
                if angle < 126.0 and not feedback:
                    feedback.append("Almost parallel — sink slightly deeper (< 105°) for full rep.")

        if front_cues:
            status = "caution"
            score -= 15

        return ExerciseFrameResult(
            exercise="squat",
            mode=mode,
            is_plank=False,
            primary_angle_deg=round(angle, 1),
            phase=self.phase,
            rep_count=self.rep_count,
            form_status=status,
            form_score=max(0, min(100, score)),
            ml_stage=ml_stage,
            ml_confidence=round(ml_conf, 3) if ml_conf is not None else None,
            angle_source=ang_src,
            feedback=feedback,
            front_coronal_feedback=front_cues,
            pose_detected_side=bool(side_lms),
            pose_detected_front=bool(front_lms),
            avg_visibility=round(vis, 3),
            side_landmarks=self._serialize_lms(side_lms),
            front_landmarks=self._serialize_lms(front_lms),
            stereo_3d=stereo_3d,
        )

    # ------------------------------------------------------------------
    # 2. PUSH-UP (3D/2D Elbow Angle + pushup_stage MLP + plank_form MLP)
    # ------------------------------------------------------------------
    def _eval_pushup(
        self, lm_map, world_map, dt, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (11, 13, 15), (12, 14, 16))
        if sel is None:
            return self._missing_joints_result("Shoulder, elbow, and wrist must be visible for push-ups.", mode, front_cues, side_lms, front_lms, stereo_3d)

        side_name, triplet, vis = sel
        sh_i = triplet[0]
        raw_angle, ang_src = _fused_angle(lm_map, world_map, triplet)
        angle = self._filter_val(self._f_primary, raw_angle, dt)
        self._record_extrema(angle)

        ml_stage = None
        ml_form = None
        ml_conf = None
        p_down = 0.0
        if len(lm_map) >= 10:
            pred = exercise_ml.predict("pushup_stage", lm_map)
            if pred:
                ml_stage, ml_conf, probs = pred
                p_down = probs.get("down", 0.0)
            pf = exercise_ml.predict("plank_form", lm_map)
            if pf:
                ml_form = pf[0]

        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"
        score = 100

        align_deg: Optional[float] = None
        hip_i = 23 if side_name == "left" else 24
        ank_i = 27 if side_name == "left" else 28
        if hip_i in lm_map and ank_i in lm_map and lm_map[hip_i].visibility > 0.35 and lm_map[ank_i].visibility > 0.35:
            align_deg = compute_joint_angle(_pt2(lm_map[sh_i]), _pt2(lm_map[hip_i]), _pt2(lm_map[ank_i]))
            if align_deg < 152.0:
                offset = _signed_hip_offset(_pt2(lm_map[sh_i]), _pt2(lm_map[hip_i]), _pt2(lm_map[ank_i]))
                if offset > 0:
                    feedback.append("Hips sagging — tighten core and glutes.")
                else:
                    feedback.append("Hips piked too high — maintain a rigid straight body line.")
                status = "caution"
                score -= 20

        is_bottom = (angle <= 98.0) or (angle <= 108.0 and p_down >= 0.82)
        if is_bottom:
            self._bottom_streak += 1
            if self._bottom_streak >= self._min_bottom_dwell:
                self._reached_bottom = True
            self.phase = "DOWN (CHEST LOW)"
            feedback.append("Full push-up depth achieved — press strongly upward!")
        elif angle >= 150.0:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.rep_count += 1
                self._reached_bottom = False
                self.phase = "REP COMPLETE (UP)"
                feedback.append(f"Push-up #{self.rep_count} counted! Strong lockout.")
            else:
                self.phase = "UP (HIGH PLANK)"
                if not feedback:
                    feedback.append("High plank ready — lower chest with elbows ~45° from torso.")
        else:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.phase = "PRESSING UP"
                if not feedback:
                    feedback.append("Drive palms into floor to full arm extension.")
            else:
                self.phase = "LOWERING"
                if not feedback:
                    feedback.append("Lower under control until elbows break 98°.")

        if front_cues:
            score -= 12

        return ExerciseFrameResult(
            exercise="pushup",
            mode=mode,
            is_plank=False,
            primary_angle_deg=round(angle, 1),
            alignment_angle_deg=round(align_deg, 1) if align_deg is not None else None,
            phase=self.phase,
            rep_count=self.rep_count,
            form_status=status,
            form_score=max(0, min(100, score)),
            ml_stage=ml_stage,
            ml_form_class=ml_form,
            ml_confidence=round(ml_conf, 3) if ml_conf is not None else None,
            angle_source=ang_src,
            feedback=feedback,
            front_coronal_feedback=front_cues,
            pose_detected_side=bool(side_lms),
            pose_detected_front=bool(front_lms),
            avg_visibility=round(vis, 3),
            side_landmarks=self._serialize_lms(side_lms),
            front_landmarks=self._serialize_lms(front_lms),
            stereo_3d=stereo_3d,
        )

    # ------------------------------------------------------------------
    # 3. BICEP CURL (3D/2D Elbow Angle + 15k-Frame bicep_form MLP)
    # ------------------------------------------------------------------
    def _eval_bicep_curl(
        self, lm_map, world_map, dt, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (11, 13, 15), (12, 14, 16))
        if sel is None:
            return self._missing_joints_result("Shoulder, elbow, and wrist must be visible for bicep curls.", mode, front_cues, side_lms, front_lms, stereo_3d)

        _, triplet, vis = sel
        sh_i, el_i = triplet[0], triplet[1]
        raw_angle, ang_src = _fused_angle(lm_map, world_map, triplet)
        angle = self._filter_val(self._f_primary, raw_angle, dt)
        self._record_extrema(angle)

        ml_form = None
        ml_conf = None
        lean_prob = 0.0
        if len(lm_map) >= 7:
            pred = exercise_ml.predict("bicep_form", lm_map)
            if pred:
                ml_form, ml_conf, probs = pred
                lean_prob = probs.get("L", 0.0)

        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"
        score = 100

        upper_arm_tilt = _vertical_tilt_deg(_pt2(lm_map[sh_i]), _pt2(lm_map[el_i]))
        if upper_arm_tilt > 32.0:
            feedback.append(f"Upper arm swinging ({upper_arm_tilt:.0f}°) — pin elbow closer to ribs.")
            status = "caution"
            score -= 18

        if lean_prob >= 0.78 and 23 in lm_map and 24 in lm_map:
            feedback.append("ML Form Alert: Torso leaning back to swing weight — brace core upright.")
            status = "caution"
            score -= 20

        if angle <= 58.0:
            self._bottom_streak += 1
            if self._bottom_streak >= self._min_bottom_dwell:
                self._reached_bottom = True
            self.phase = "PEAK FLEXION (UP)"
            feedback.append("Full bicep contraction — lower slowly with control.")
        elif angle >= 145.0:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.rep_count += 1
                self._reached_bottom = False
                self.phase = "REP COMPLETE (EXTENDED)"
                feedback.append(f"Curl #{self.rep_count} completed! Full extension.")
            else:
                self.phase = "EXTENDED (DOWN)"
                if not feedback:
                    feedback.append("Arms extended — curl smoothly without swinging torso.")
        else:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.phase = "LOWERING (ECCENTRIC)"
                if not feedback:
                    feedback.append("Control the eccentric descent to full extension.")
            else:
                self.phase = "CURLING (CONCENTRIC)"
                if not feedback:
                    feedback.append("Drive wrist toward shoulder to peak contraction (< 58°).")

        return ExerciseFrameResult(
            exercise="bicep_curl",
            mode=mode,
            is_plank=False,
            primary_angle_deg=round(angle, 1),
            phase=self.phase,
            rep_count=self.rep_count,
            form_status=status,
            form_score=max(0, min(100, score)),
            ml_form_class="LEAN_BACK" if (ml_form == "L" and lean_prob >= 0.78) else ("CORRECT" if ml_form else None),
            ml_confidence=round(ml_conf, 3) if ml_conf is not None else None,
            angle_source=ang_src,
            feedback=feedback,
            front_coronal_feedback=front_cues,
            pose_detected_side=bool(side_lms),
            pose_detected_front=bool(front_lms),
            avg_visibility=round(vis, 3),
            side_landmarks=self._serialize_lms(side_lms),
            front_landmarks=self._serialize_lms(front_lms),
            stereo_3d=stereo_3d,
        )

    # ------------------------------------------------------------------
    # 4. LUNGE (Bilateral Knees + 24k lunge_stage MLP + 17k lunge_err MLP)
    # ------------------------------------------------------------------
    def _eval_lunge(
        self, lm_map, world_map, dt, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        l_ok = all(i in lm_map for i in (23, 25, 27))
        r_ok = all(i in lm_map for i in (24, 26, 28))
        if not l_ok and not r_ok:
            return self._missing_joints_result("Hips, knees, and ankles must be visible for lunge analysis.", mode, front_cues, side_lms, front_lms, stereo_3d)

        l_vis = sum(lm_map[i].visibility for i in (23, 25, 27)) / 3.0 if l_ok else 0.0
        r_vis = sum(lm_map[i].visibility for i in (24, 26, 28)) / 3.0 if r_ok else 0.0
        if max(l_vis, r_vis) < 0.25:
            return self._missing_joints_result("Low knee/hip visibility — ensure both legs are in frame.", mode, front_cues, side_lms, front_lms, stereo_3d)

        left_angle: Optional[float] = None
        right_angle: Optional[float] = None
        ang_src: Literal["2d", "3d_world"] = "2d"
        if l_ok and l_vis >= 0.20:
            raw_l, ang_src = _fused_angle(lm_map, world_map, (23, 25, 27))
            left_angle = self._filter_val(self._f_left, raw_l, dt)
        if r_ok and r_vis >= 0.20:
            raw_r, ang_src_r = _fused_angle(lm_map, world_map, (24, 26, 28))
            if ang_src_r == "3d_world":
                ang_src = "3d_world"
            right_angle = self._filter_val(self._f_right, raw_r, dt)

        if left_angle is not None and right_angle is not None:
            primary = min(left_angle, right_angle)
            secondary = max(left_angle, right_angle)
            avg_vis = 0.5 * (l_vis + r_vis)
            lead_leg = "left" if left_angle <= right_angle else "right"
        elif left_angle is not None:
            primary = secondary = left_angle
            avg_vis = l_vis
            lead_leg = "left"
        else:
            primary = secondary = float(right_angle)
            avg_vis = r_vis
            lead_leg = "right"

        self._record_extrema(primary)

        ml_stage = None
        ml_form = None
        ml_conf = None
        p_down = 0.0
        p_kot_err = 0.0
        if len(lm_map) >= 10:
            st_pred = exercise_ml.predict("lunge_stage", lm_map)
            if st_pred:
                ml_stage, ml_conf, probs = st_pred
                p_down = probs.get("D", 0.0)
            er_pred = exercise_ml.predict("lunge_err", lm_map)
            if er_pred:
                ml_form, _, eprobs = er_pred
                p_kot_err = eprobs.get("L", 0.0)

        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"
        score = 100

        sh_pt = _pt2(lm_map[11]) if (11 in lm_map and lm_map[11].visibility >= (lm_map[12].visibility if 12 in lm_map else 0)) else (_pt2(lm_map[12]) if 12 in lm_map else None)
        hp_pt = _pt2(lm_map[23]) if (23 in lm_map and lm_map[23].visibility >= (lm_map[24].visibility if 24 in lm_map else 0)) else (_pt2(lm_map[24]) if 24 in lm_map else None)
        if sh_pt and hp_pt:
            torso_tilt = _vertical_tilt_deg(sh_pt, hp_pt)
            if torso_tilt > 28.0:
                feedback.append(f"Keep torso vertical (lean {torso_tilt:.0f}°) during lunge.")
                status = "caution"
                score -= 15

        both_bent = (left_angle is None or right_angle is None) or (secondary <= 142.0)
        both_extended = (left_angle is None or left_angle >= 150.0) and (right_angle is None or right_angle >= 150.0)
        is_lowered = (primary <= 106.0 and both_bent) or (primary <= 114.0 and p_down >= 0.80)

        if is_lowered:
            self._bottom_streak += 1
            if self._bottom_streak >= self._min_bottom_dwell:
                self._reached_bottom = True
                self._active_lunge_leg = lead_leg
            self.phase = f"LOWERED ({lead_leg.upper()} LEAD)"
            if p_kot_err >= 0.78:
                feedback.append("ML Form Alert: Front knee driving far past toes — take a longer stride.")
                status = "caution"
                score -= 18
            else:
                feedback.append("Clean lunge depth on both knees — push back to standing!")
        elif both_extended:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.rep_count += 1
                if self._active_lunge_leg == "left":
                    self.left_rep_count += 1
                else:
                    self.right_rep_count += 1
                self._reached_bottom = False
                self.phase = "RETURN COMPLETE (UP)"
                feedback.append(
                    f"Lunge #{self.rep_count} counted (L:{self.left_rep_count} / R:{self.right_rep_count})."
                )
            else:
                self.phase = "UP (STANDING)"
                if not feedback:
                    feedback.append("Step out and drop hips vertically until both knees approach 90°.")
        else:
            self._bottom_streak = 0
            if self._reached_bottom:
                self.phase = "RETURNING UP"
                if not feedback:
                    feedback.append("Drive off front heel back to tall standing posture.")
            else:
                self.phase = "LOWERING"
                if not feedback:
                    feedback.append("Sink straight down until front & back knees bend near 90°.")

        if front_cues:
            status = "caution"
            score -= 12

        return ExerciseFrameResult(
            exercise="lunge",
            mode=mode,
            is_plank=False,
            primary_angle_deg=round(primary, 1),
            secondary_angle_deg=round(secondary, 1),
            left_angle_deg=round(left_angle, 1) if left_angle is not None else None,
            right_angle_deg=round(right_angle, 1) if right_angle is not None else None,
            phase=self.phase,
            rep_count=self.rep_count,
            left_rep_count=self.left_rep_count,
            right_rep_count=self.right_rep_count,
            form_status=status,
            form_score=max(0, min(100, score)),
            ml_stage=ml_stage,
            ml_form_class="KNEE_OVER_TOE" if (ml_form == "L" and p_kot_err >= 0.78) else ("CORRECT" if ml_form else None),
            ml_confidence=round(ml_conf, 3) if ml_conf is not None else None,
            angle_source=ang_src,
            feedback=feedback,
            front_coronal_feedback=front_cues,
            pose_detected_side=bool(side_lms),
            pose_detected_front=bool(front_lms),
            avg_visibility=round(avg_vis, 3),
            side_landmarks=self._serialize_lms(side_lms),
            front_landmarks=self._serialize_lms(front_lms),
            stereo_3d=stereo_3d,
        )

    # ------------------------------------------------------------------
    # 5. PLANK (Time-Based Hold + 28k-Frame plank_form MLP — ZERO REP COUNT)
    # ------------------------------------------------------------------
    def _eval_plank(
        self, lm_map, world_map, dt, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (11, 23, 27), (12, 24, 28))
        if sel is None:
            self.current_streak_sec = 0.0
            self._was_plank_aligned = False
            return self._missing_joints_result("Shoulder, hip, and ankle must be visible in side view for plank.", mode, front_cues, side_lms, front_lms, stereo_3d)

        _, triplet, vis = sel
        sh_i, hip_i, ank_i = triplet
        p_sh = _pt2(lm_map[sh_i])
        p_hp = _pt2(lm_map[hip_i])
        p_ak = _pt2(lm_map[ank_i])

        raw_align, ang_src = _fused_angle(lm_map, world_map, triplet)
        align = self._filter_val(self._f_align, raw_align, dt)
        self._record_extrema(align)

        horiz_tilt = _horizontal_tilt_deg(p_sh, p_ak)
        hip_offset = _signed_hip_offset(p_sh, p_hp, p_ak)

        ml_form = None
        ml_conf = None
        ml_probs: Dict[str, float] = {}
        if len(lm_map) >= 12:
            pred = exercise_ml.predict("plank_form", lm_map)
            if pred:
                ml_form, ml_conf, ml_probs = pred

        feedback: List[str] = []
        plank_aligned = False
        status: Literal["optimal", "caution", "warning", "idle"] = "idle"
        score = 100

        if horiz_tilt > 40.0:
            self.current_streak_sec = 0.0
            self._was_plank_aligned = False
            self.phase = "READY — ASSUME PLANK"
            status = "idle"
            score = 0
            feedback.append(f"Body angle is upright ({horiz_tilt:.0f}° from horizontal). Drop into horizontal plank position.")
        else:
            geom_aligned = (align >= 158.0 and abs(hip_offset) <= 0.10)
            ml_flags_sag = ml_probs.get("L", 0.0) >= 0.84 and hip_offset > 0.04
            ml_flags_pike = ml_probs.get("H", 0.0) >= 0.84 and hip_offset < -0.04

            if geom_aligned and not ml_flags_sag and not ml_flags_pike:
                plank_aligned = True
                if self._was_plank_aligned:
                    self.hold_duration_sec += dt
                    self.current_streak_sec += dt
                    if self.current_streak_sec > self.best_hold_sec:
                        self.best_hold_sec = self.current_streak_sec
                self._was_plank_aligned = True
                self.phase = "HOLDING — ALIGNED"
                status = "optimal"
                score = int(min(100, max(78, round(100 - abs(180.0 - align) * 0.8))))
                feedback.append(
                    f"Solid plank alignment ({align:.0f}°)! Hold steady — timer running ({self.hold_duration_sec:.1f}s)."
                )
            else:
                self.current_streak_sec = 0.0
                self._was_plank_aligned = False
                if ml_flags_sag or hip_offset > 0:
                    self.phase = "DRIFT — HIPS SAGGING"
                    status = "warning"
                    score = 52
                    feedback.append(f"Hips sagging ({align:.0f}°)! Engage abs and lift pelvis back in line.")
                else:
                    self.phase = "DRIFT — HIPS TOO HIGH"
                    status = "warning"
                    score = 55
                    feedback.append(f"Hips piked too high ({align:.0f}°)! Lower hips to align shoulder-hip-ankle.")

        ml_label_map = {"C": "CORRECT", "L": "LOW_BACK_SAG", "H": "HIGH_BACK_PIKE"}
        return ExerciseFrameResult(
            exercise="plank",
            mode=mode,
            is_plank=True,
            primary_angle_deg=round(align, 1),
            alignment_angle_deg=round(align, 1),
            phase=self.phase,
            rep_count=None,  # Claim 8 & Step 10: NEVER increment/expose rep counter for plank
            hold_duration_sec=round(self.hold_duration_sec, 2),
            best_hold_sec=round(self.best_hold_sec, 2),
            plank_aligned=plank_aligned,
            form_status=status,
            form_score=score,
            ml_form_class=ml_label_map.get(ml_form, ml_form) if ml_form else None,
            ml_confidence=round(ml_conf, 3) if ml_conf is not None else None,
            angle_source=ang_src,
            feedback=feedback,
            front_coronal_feedback=front_cues,
            pose_detected_side=bool(side_lms),
            pose_detected_front=bool(front_lms),
            avg_visibility=round(vis, 3),
            side_landmarks=self._serialize_lms(side_lms),
            front_landmarks=self._serialize_lms(front_lms),
            stereo_3d=stereo_3d,
        )

    def _missing_joints_result(
        self, msg: str, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        is_plank = self.exercise == "plank"
        return ExerciseFrameResult(
            exercise=self.exercise,
            mode=mode,
            is_plank=is_plank,
            phase="LOW VISIBILITY",
            rep_count=None if is_plank else self.rep_count,
            left_rep_count=self.left_rep_count if self.exercise == "lunge" else None,
            right_rep_count=self.right_rep_count if self.exercise == "lunge" else None,
            hold_duration_sec=round(self.hold_duration_sec, 2),
            best_hold_sec=round(self.best_hold_sec, 2),
            plank_aligned=False,
            form_status="idle",
            form_score=0,
            feedback=[msg],
            front_coronal_feedback=front_cues,
            pose_detected_side=bool(side_lms),
            pose_detected_front=bool(front_lms),
            avg_visibility=0.0,
            side_landmarks=self._serialize_lms(side_lms),
            front_landmarks=self._serialize_lms(front_lms),
            stereo_3d=stereo_3d,
        )
