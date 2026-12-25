"""Block 108: Exercise Angle, Repetition, and Hold-Time Analysis Unit.

Implements Section 9.6 and Algorithm 1 Steps 7-11 of FitForm:
- Exact joint angle equation:
      theta = arccos[(BA . BC) / (|BA| * |BC|)]
- Five complete exercises:
    1. Squat       — hip, knee, ankle -> knee angle; down/up phase & reps
    2. Push-up     — shoulder, elbow, wrist -> elbow angle; down/up phase & reps
    3. Bicep curl  — shoulder, elbow, wrist -> elbow angle; arm flexion phase & reps
    4. Lunge       — hip, knee, ankle -> BOTH left & right knee angles; lowering/return & reps
    5. Plank       — shoulder, hip, ankle alignment -> time-based hold duration & posture status
                     (STRICTLY NO REPETITION COUNTER — rep_count is always None)
- Dual-view coronal checks from front camera feed (knee valgus, shoulder levelness)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from backend.schemas import ExerciseFrameResult, LandmarkPoint

ExerciseType = Literal["squat", "pushup", "bicep_curl", "lunge", "plank"]


def compute_joint_angle(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
) -> float:
    """Compute interior angle (degrees) at vertex B formed by vectors BA and BC.

    Implements Section 9.6:
        theta = arccos[(BA . BC) / (|BA| * |BC|)]
    Works identically for 2D (x, y) and 3D (x, y, z) points.
    """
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


def _pt2(lm: LandmarkPoint) -> Tuple[float, float]:
    return (lm.px, lm.py) if (lm.px != 0.0 or lm.py != 0.0) else (lm.x, lm.y)


def _select_best_side(
    lm_map: Dict[int, LandmarkPoint],
    left_ids: Tuple[int, int, int],
    right_ids: Tuple[int, int, int],
) -> Optional[Tuple[str, Tuple[int, int, int], float]]:
    """Select whichever body side (left or right) has higher average landmark visibility."""
    l_ok = all(i in lm_map for i in left_ids)
    r_ok = all(i in lm_map for i in right_ids)
    l_vis = sum(lm_map[i].visibility for i in left_ids) / 3.0 if l_ok else -1.0
    r_vis = sum(lm_map[i].visibility for i in right_ids) / 3.0 if r_ok else -1.0
    if max(l_vis, r_vis) < 0.25:
        return None
    if l_vis >= r_vis:
        return ("left", left_ids, l_vis)
    return ("right", right_ids, r_vis)


def _signed_hip_offset(
    shoulder: Tuple[float, float],
    hip: Tuple[float, float],
    ankle: Tuple[float, float],
) -> float:
    """Return signed vertical deviation of hip relative to shoulder-ankle line.

    In image coordinates (y increases downward):
      positive => hip is BELOW the line (sagging)
      negative => hip is ABOVE the line (piking / hips too high)
    Normalized by shoulder-to-ankle segment length.
    """
    sx, sy = shoulder
    hx, hy = hip
    ax, ay = ankle
    dx = ax - sx
    dy = ay - sy
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 0.0
    # Interpolate expected line y at hip's x-position (when body is roughly horizontal)
    if abs(dx) > 1e-6:
        t = (hx - sx) / dx
        y_line = sy + t * dy
        return (hy - y_line) / length
    return 0.0


def _horizontal_tilt_deg(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Acute angle (0..90 deg) of segment p1-p2 from horizontal."""
    dx = abs(p2[0] - p1[0])
    dy = abs(p2[1] - p1[1])
    if dx < 1e-8 and dy < 1e-8:
        return 90.0
    return math.degrees(math.atan2(dy, dx))


def _vertical_tilt_deg(p_top: Tuple[float, float], p_bot: Tuple[float, float]) -> float:
    """Acute angle (0..90 deg) of segment from vertical axis."""
    dx = abs(p_top[0] - p_bot[0])
    dy = abs(p_bot[1] - p_top[1])
    if dx < 1e-8 and dy < 1e-8:
        return 0.0
    return math.degrees(math.atan2(dx, dy))


@dataclass
class ExerciseAnalyzer:
    """Stateful real-time analyzer for a single exercise session (Block 108)."""

    exercise: ExerciseType = "squat"
    smoothing_alpha: float = 0.65

    # Dynamic rep-tracking state (unused for plank)
    phase: str = "READY"
    rep_count: int = 0
    left_rep_count: int = 0
    right_rep_count: int = 0
    _reached_bottom: bool = False
    _active_lunge_leg: Optional[str] = None
    _ema_primary: Optional[float] = None
    _ema_left: Optional[float] = None
    _ema_right: Optional[float] = None
    _ema_align: Optional[float] = None

    # Plank hold-time state (time-based ONLY)
    hold_duration_sec: float = 0.0
    current_streak_sec: float = 0.0
    best_hold_sec: float = 0.0
    _was_plank_aligned: bool = False
    _last_timestamp: Optional[float] = None

    # Session extrema for summary report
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
        self._active_lunge_leg = None
        self._ema_primary = None
        self._ema_left = None
        self._ema_right = None
        self._ema_align = None
        self.hold_duration_sec = 0.0
        self.current_streak_sec = 0.0
        self.best_hold_sec = 0.0
        self._was_plank_aligned = False
        self._last_timestamp = None
        self.min_angle_seen = None
        self.max_angle_seen = None
        self.notes = []

    def _smooth(self, prev: Optional[float], new_val: float) -> float:
        if prev is None:
            return new_val
        return self.smoothing_alpha * new_val + (1.0 - self.smoothing_alpha) * prev

    def _record_extrema(self, angle: float) -> None:
        if self.min_angle_seen is None or angle < self.min_angle_seen:
            self.min_angle_seen = round(angle, 1)
        if self.max_angle_seen is None or angle > self.max_angle_seen:
            self.max_angle_seen = round(angle, 1)

    def _analyze_front_coronal(
        self, front_landmarks: Optional[List[LandmarkPoint]]
    ) -> List[str]:
        """Supplementary front-view posture checks when dual-view feeds are active."""
        if not front_landmarks:
            return []
        fmap = {lm.index: lm for lm in front_landmarks}
        cues: List[str] = []

        # Shoulder levelness check (all exercises)
        if 11 in fmap and 12 in fmap and fmap[11].visibility > 0.4 and fmap[12].visibility > 0.4:
            sh_w = max(abs(fmap[11].px - fmap[12].px), 1.0)
            sh_dy = abs(fmap[11].py - fmap[12].py)
            if sh_dy / sh_w > 0.16:
                cues.append("Front View: Level your shoulders — slight lateral tilt detected.")

        # Knee valgus / inward collapse check for squat & lunge
        if self.exercise in ("squat", "lunge"):
            if all(i in fmap and fmap[i].visibility > 0.4 for i in (25, 26, 27, 28)):
                knee_dx = abs(fmap[25].px - fmap[26].px)
                ankle_dx = max(abs(fmap[27].px - fmap[28].px), 1.0)
                if knee_dx < 0.72 * ankle_dx:
                    cues.append("Front View: Avoid knee valgus — press knees outward over toes.")
        return cues

    def process_frame(
        self,
        side_landmarks: Optional[List[LandmarkPoint]],
        front_landmarks: Optional[List[LandmarkPoint]] = None,
        timestamp: Optional[float] = None,
        stereo_3d: Optional[Dict[str, object]] = None,
    ) -> ExerciseFrameResult:
        """Analyze one frame (or dual-view frame pair) and update FSM / plank timer."""
        now = timestamp if timestamp is not None else time.monotonic()
        dt = 0.0
        if self._last_timestamp is not None:
            raw_dt = now - self._last_timestamp
            # Clamp dt so pauses/network stalls don't inflate plank hold time
            dt = max(0.0, min(raw_dt, 0.5))
        self._last_timestamp = now

        # Primary landmarks come from side view per Section 9.6; fallback to front if single-cam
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
                feedback=["Step fully into frame so key joints are clearly visible."],
                front_coronal_feedback=front_cues,
                pose_detected_side=bool(side_landmarks),
                pose_detected_front=bool(front_landmarks),
                avg_visibility=0.0,
                stereo_3d=stereo_3d,
            )

        lm_map = {lm.index: lm for lm in active_lms}

        if self.exercise == "squat":
            return self._eval_squat(lm_map, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        if self.exercise == "pushup":
            return self._eval_pushup(lm_map, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        if self.exercise == "bicep_curl":
            return self._eval_bicep_curl(lm_map, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        if self.exercise == "lunge":
            return self._eval_lunge(lm_map, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)
        return self._eval_plank(lm_map, dt, mode, front_cues, side_landmarks, front_landmarks, stereo_3d)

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
    # 1. SQUAT
    # ------------------------------------------------------------------
    def _eval_squat(
        self, lm_map, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (23, 25, 27), (24, 26, 28))
        if sel is None:
            return self._missing_joints_result("Hip, knee, and ankle must be visible for squat analysis.", mode, front_cues, side_lms, front_lms, stereo_3d)

        side_name, (hip_i, knee_i, ankle_i), vis = sel
        raw_angle = compute_joint_angle(_pt2(lm_map[hip_i]), _pt2(lm_map[knee_i]), _pt2(lm_map[ankle_i]))
        angle = self._smooth(self._ema_primary, raw_angle)
        self._ema_primary = angle
        self._record_extrema(angle)

        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"

        # Torso lean check
        sh_i = 11 if side_name == "left" else 12
        if sh_i in lm_map and lm_map[sh_i].visibility > 0.35:
            lean = _vertical_tilt_deg(_pt2(lm_map[sh_i]), _pt2(lm_map[hip_i]))
            if lean > 45.0:
                feedback.append(f"Excessive forward torso lean ({lean:.0f}°); keep chest proud.")
                status = "caution"

        # FSM: Down/Up phases
        if angle <= 105.0:
            self._reached_bottom = True
            self.phase = "BOTTOM (PARALLEL)"
            feedback.append("Solid squat depth reached — drive upward through heels!")
        elif angle >= 152.0:
            if self._reached_bottom:
                self.rep_count += 1
                self._reached_bottom = False
                self.phase = "REP COMPLETE (UP)"
                feedback.append(f"Rep #{self.rep_count} locked in! Clean lockout.")
            else:
                self.phase = "UP (STANDING)"
                if not feedback:
                    feedback.append("Standing ready — hinge hips back and descend with control.")
        else:
            if self._reached_bottom:
                self.phase = "ASCENDING"
                if not feedback:
                    feedback.append("Press through midfoot to full hip/knee extension.")
            else:
                self.phase = "DESCENDING"
                if angle < 125.0 and not feedback:
                    feedback.append("Almost parallel — drop slightly lower (< 100°) for full rep.")

        if front_cues:
            status = "caution"

        return ExerciseFrameResult(
            exercise="squat",
            mode=mode,
            is_plank=False,
            primary_angle_deg=round(angle, 1),
            phase=self.phase,
            rep_count=self.rep_count,
            form_status=status,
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
    # 2. PUSH-UP
    # ------------------------------------------------------------------
    def _eval_pushup(
        self, lm_map, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (11, 13, 15), (12, 14, 16))
        if sel is None:
            return self._missing_joints_result("Shoulder, elbow, and wrist must be visible for push-ups.", mode, front_cues, side_lms, front_lms, stereo_3d)

        side_name, (sh_i, el_i, wr_i), vis = sel
        raw_angle = compute_joint_angle(_pt2(lm_map[sh_i]), _pt2(lm_map[el_i]), _pt2(lm_map[wr_i]))
        angle = self._smooth(self._ema_primary, raw_angle)
        self._ema_primary = angle
        self._record_extrema(angle)

        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"

        # Check torso alignment (shoulder-hip-ankle) during push-up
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
                    feedback.append("Hips piked too high — maintain a rigid straight plank line.")
                status = "caution"

        if angle <= 98.0:
            self._reached_bottom = True
            self.phase = "DOWN (CHEST LOW)"
            feedback.append("Full push-up depth achieved — press strongly upward!")
        elif angle >= 150.0:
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
            if self._reached_bottom:
                self.phase = "PRESSING UP"
                if not feedback:
                    feedback.append("Drive palms into floor to full arm extension.")
            else:
                self.phase = "LOWERING"
                if not feedback:
                    feedback.append("Lower under control until elbows break 90°.")

        return ExerciseFrameResult(
            exercise="pushup",
            mode=mode,
            is_plank=False,
            primary_angle_deg=round(angle, 1),
            alignment_angle_deg=round(align_deg, 1) if align_deg is not None else None,
            phase=self.phase,
            rep_count=self.rep_count,
            form_status=status,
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
    # 3. BICEP CURL
    # ------------------------------------------------------------------
    def _eval_bicep_curl(
        self, lm_map, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (11, 13, 15), (12, 14, 16))
        if sel is None:
            return self._missing_joints_result("Shoulder, elbow, and wrist must be visible for bicep curls.", mode, front_cues, side_lms, front_lms, stereo_3d)

        _, (sh_i, el_i, wr_i), vis = sel
        raw_angle = compute_joint_angle(_pt2(lm_map[sh_i]), _pt2(lm_map[el_i]), _pt2(lm_map[wr_i]))
        angle = self._smooth(self._ema_primary, raw_angle)
        self._ema_primary = angle
        self._record_extrema(angle)

        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"

        # Upper-arm swing check (shoulder-elbow vs vertical)
        upper_arm_tilt = _vertical_tilt_deg(_pt2(lm_map[sh_i]), _pt2(lm_map[el_i]))
        if upper_arm_tilt > 32.0:
            feedback.append(f"Upper arm swinging ({upper_arm_tilt:.0f}°) — pin elbow closer to ribs.")
            status = "caution"

        if angle <= 58.0:
            self._reached_bottom = True
            self.phase = "PEAK FLEXION (UP)"
            feedback.append("Full bicep contraction — lower slowly with control.")
        elif angle >= 145.0:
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
            if self._reached_bottom:
                self.phase = "LOWERING (ECCENTRIC)"
                if not feedback:
                    feedback.append("Control the eccentric descent to full extension.")
            else:
                self.phase = "CURLING (CONCENTRIC)"
                if not feedback:
                    feedback.append("Drive wrist toward shoulder to peak contraction (< 52°).")

        return ExerciseFrameResult(
            exercise="bicep_curl",
            mode=mode,
            is_plank=False,
            primary_angle_deg=round(angle, 1),
            phase=self.phase,
            rep_count=self.rep_count,
            form_status=status,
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
    # 4. LUNGE (Bilateral Left & Right Knee Angles)
    # ------------------------------------------------------------------
    def _eval_lunge(
        self, lm_map, mode, front_cues, side_lms, front_lms, stereo_3d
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
        if l_ok and l_vis >= 0.20:
            raw_l = compute_joint_angle(_pt2(lm_map[23]), _pt2(lm_map[25]), _pt2(lm_map[27]))
            left_angle = self._smooth(self._ema_left, raw_l)
            self._ema_left = left_angle
        if r_ok and r_vis >= 0.20:
            raw_r = compute_joint_angle(_pt2(lm_map[24]), _pt2(lm_map[26]), _pt2(lm_map[28]))
            right_angle = self._smooth(self._ema_right, raw_r)
            self._ema_right = right_angle

        # Primary = deeper flexed knee; Secondary = opposite knee
        if left_angle is not None and right_angle is not None:
            primary = min(left_angle, right_angle)
            secondary = max(left_angle, right_angle)
            avg_vis = 0.5 * (l_vis + r_vis)
            lead_leg = "left" if left_angle <= right_angle else "right"
        elif left_angle is not None:
            primary = left_angle
            secondary = left_angle
            avg_vis = l_vis
            lead_leg = "left"
        else:
            primary = float(right_angle)
            secondary = float(right_angle)
            avg_vis = r_vis
            lead_leg = "right"

        self._record_extrema(primary)
        feedback: List[str] = []
        status: Literal["optimal", "caution", "warning", "idle"] = "optimal"

        # Torso uprightness check
        sh_pt = _pt2(lm_map[11]) if (11 in lm_map and lm_map[11].visibility >= (lm_map[12].visibility if 12 in lm_map else 0)) else (_pt2(lm_map[12]) if 12 in lm_map else None)
        hp_pt = _pt2(lm_map[23]) if (23 in lm_map and lm_map[23].visibility >= (lm_map[24].visibility if 24 in lm_map else 0)) else (_pt2(lm_map[24]) if 24 in lm_map else None)
        if sh_pt and hp_pt:
            torso_tilt = _vertical_tilt_deg(sh_pt, hp_pt)
            if torso_tilt > 28.0:
                feedback.append(f"Keep torso vertical (lean {torso_tilt:.0f}°) during lunge.")
                status = "caution"

        # Bilateral lunge depth check
        # Lowered phase: active knee <= 102 deg (and if both visible, trailing knee also bending <= 135 deg)
        both_bent = (left_angle is None or right_angle is None) or (secondary <= 142.0)
        both_extended = (left_angle is None or left_angle >= 150.0) and (right_angle is None or right_angle >= 150.0)

        if primary <= 106.0 and both_bent:
            self._reached_bottom = True
            self._active_lunge_leg = lead_leg
            self.phase = f"LOWERED ({lead_leg.upper()} LEAD)"
            feedback.append("Clean lunge depth on both knees — push back to standing!")
        elif both_extended:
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
    # 5. PLANK (Time-Based Hold Duration — STRICTLY ZERO REP COUNTER)
    # ------------------------------------------------------------------
    def _eval_plank(
        self, lm_map, dt: float, mode, front_cues, side_lms, front_lms, stereo_3d
    ) -> ExerciseFrameResult:
        sel = _select_best_side(lm_map, (11, 23, 27), (12, 24, 28))
        if sel is None:
            self.current_streak_sec = 0.0
            self._was_plank_aligned = False
            return self._missing_joints_result("Shoulder, hip, and ankle must be visible in side view for plank.", mode, front_cues, side_lms, front_lms, stereo_3d)

        _, (sh_i, hip_i, ank_i), vis = sel
        p_sh = _pt2(lm_map[sh_i])
        p_hp = _pt2(lm_map[hip_i])
        p_ak = _pt2(lm_map[ank_i])

        raw_align = compute_joint_angle(p_sh, p_hp, p_ak)
        align = self._smooth(self._ema_align, raw_align)
        self._ema_align = align
        self._record_extrema(align)

        horiz_tilt = _horizontal_tilt_deg(p_sh, p_ak)
        hip_offset = _signed_hip_offset(p_sh, p_hp, p_ak)

        feedback: List[str] = []
        plank_aligned = False
        status: Literal["optimal", "caution", "warning", "idle"] = "idle"

        # Must be roughly horizontal (<= 40 deg from horizontal) to be in plank posture
        if horiz_tilt > 40.0:
            self.current_streak_sec = 0.0
            self._was_plank_aligned = False
            self.phase = "READY — ASSUME PLANK"
            status = "idle"
            feedback.append(f"Body angle is upright ({horiz_tilt:.0f}° from horizontal). Drop into horizontal plank position.")
        elif align >= 158.0 and abs(hip_offset) <= 0.10:
            plank_aligned = True
            if self._was_plank_aligned:
                self.hold_duration_sec += dt
                self.current_streak_sec += dt
                if self.current_streak_sec > self.best_hold_sec:
                    self.best_hold_sec = self.current_streak_sec
            self._was_plank_aligned = True
            self.phase = "HOLDING — ALIGNED"
            status = "optimal"
            feedback.append(
                f"Solid plank alignment ({align:.0f}°)! Hold steady — timer running ({self.hold_duration_sec:.1f}s)."
            )
        else:
            self.current_streak_sec = 0.0
            self._was_plank_aligned = False
            if hip_offset > 0:
                self.phase = "DRIFT — HIPS SAGGING"
                status = "warning"
                feedback.append(f"Hips sagging ({align:.0f}°)! Engage abs and lift pelvis back in line.")
            else:
                self.phase = "DRIFT — HIPS TOO HIGH"
                status = "warning"
                feedback.append(f"Hips piked too high ({align:.0f}°)! Lower hips to align shoulder-hip-ankle.")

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
            feedback=[msg],
            front_coronal_feedback=front_cues,
            pose_detected_side=bool(side_lms),
            pose_detected_front=bool(front_lms),
            avg_visibility=0.0,
            side_landmarks=self._serialize_lms(side_lms),
            front_landmarks=self._serialize_lms(front_lms),
            stereo_3d=stereo_3d,
        )
