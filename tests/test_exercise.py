"""Unit tests for Block 108: Joint Angle Equation & All 5 Exercises (incl. Lunge & Plank)."""

import math
import pytest

from backend.modules.exercise import ExerciseAnalyzer, compute_joint_angle
from backend.schemas import LandmarkPoint


def _lms(coords: dict[int, tuple[float, float]], vis: float = 0.95):
    return [
        LandmarkPoint(
            index=i, name=f"lm_{i}", x=x / 640.0, y=y / 480.0,
            z=0.0, visibility=vis, px=float(x), py=float(y),
        )
        for i, (x, y) in coords.items()
    ]


def test_vector_joint_angle_2d_and_3d():
    # Right angle at origin
    assert compute_joint_angle((0, 1), (0, 0), (1, 0)) == pytest.approx(90.0, abs=1e-6)
    # Straight line 180 deg
    assert compute_joint_angle((-5, 0), (0, 0), (5, 0)) == pytest.approx(180.0, abs=1e-6)
    # 3D right angle
    assert compute_joint_angle((1, 0, 0), (0, 0, 0), (0, 0, 1)) == pytest.approx(90.0, abs=1e-6)


def _pose_with_knee_angle(angle_deg: float, left_only: bool = False):
    """Build hip-knee-ankle geometry with exact angle_deg at the knee."""
    # Knee at (300, 300), ankle straight down at (300, 400) -> vector BC = (0, 100)
    # Place hip along ray at angle_deg from +Y axis
    rad = math.radians(angle_deg)
    hx = 300.0 - 100.0 * math.sin(rad)
    hy = 300.0 + 100.0 * math.cos(rad)
    pts = {
        11: (hx, hy - 110), 12: (hx, hy - 110),
        23: (hx, hy), 25: (300, 300), 27: (300, 400),
    }
    if not left_only:
        pts.update({24: (hx, hy), 26: (300, 300), 28: (300, 400)})
    return _lms(pts)


def test_squat_counts_three_complete_reps():
    ex = ExerciseAnalyzer(exercise="squat", smoothing_alpha=1.0)
    sequence = [172, 130, 88, 125, 170, 140, 85, 165, 92, 168]
    for i, ang in enumerate(sequence):
        res = ex.process_frame(_pose_with_knee_angle(ang), timestamp=i * 0.2)
    assert res.rep_count == 3
    assert res.is_plank is False


def _pose_with_elbow_angle(angle_deg: float, horizontal: bool = True):
    """Build shoulder-elbow-wrist with exact elbow angle."""
    rad = math.radians(angle_deg)
    # Elbow at (300, 300), shoulder at (300, 200) -> BA = (0, -100)
    wx = 300.0 + 100.0 * math.sin(rad)
    wy = 300.0 - 100.0 * math.cos(rad)
    pts = {
        11: (300, 200), 13: (300, 300), 15: (wx, wy),
        12: (300, 200), 14: (300, 300), 16: (wx, wy),
        23: (430, 220) if horizontal else (300, 320),
        27: (560, 240) if horizontal else (300, 440),
    }
    return _lms(pts)


def test_pushup_and_bicep_curl_reps():
    pu = ExerciseAnalyzer(exercise="pushup", smoothing_alpha=1.0)
    for i, ang in enumerate([168, 120, 82, 165, 86, 170]):
        res = pu.process_frame(_pose_with_elbow_angle(ang, horizontal=True), timestamp=i * 0.2)
    assert res.rep_count == 2

    bc = ExerciseAnalyzer(exercise="bicep_curl", smoothing_alpha=1.0)
    for i, ang in enumerate([162, 100, 40, 158, 44, 160]):
        res_bc = bc.process_frame(_pose_with_elbow_angle(ang, horizontal=False), timestamp=i * 0.2)
    assert res_bc.rep_count == 2


def test_lunge_tracks_both_left_and_right_knees():
    ex = ExerciseAnalyzer(exercise="lunge", smoothing_alpha=1.0)

    def _lunge_pose(left_deg: float, right_deg: float):
        rl = math.radians(left_deg)
        rr = math.radians(right_deg)
        return _lms({
            11: (300, 100), 12: (300, 100),
            23: (300 - 100 * math.sin(rl), 300 + 100 * math.cos(rl)),
            25: (300, 300), 27: (300, 400),
            24: (340 - 100 * math.sin(rr), 300 + 100 * math.cos(rr)),
            26: (340, 300), 28: (340, 400),
        })

    # Rep 1: Left lead (88 deg left, 98 deg right) -> Return standing
    # Rep 2: Right lead (96 deg left, 86 deg right) -> Return standing
    frames = [(170, 170), (88, 98), (168, 170), (96, 86), (170, 168)]
    for i, (la, ra) in enumerate(frames):
        res = ex.process_frame(_lunge_pose(la, ra), timestamp=i * 0.25)

    assert res.rep_count == 2
    assert res.left_rep_count == 1
    assert res.right_rep_count == 1
    assert res.left_angle_deg is not None and res.right_angle_deg is not None


def test_plank_time_based_hold_never_increments_rep_counter():
    ex = ExerciseAnalyzer(exercise="plank", smoothing_alpha=1.0)

    # Straight horizontal plank: shoulder (160, 280), hip (340, 300), ankle (520, 320) -> 180 deg!
    aligned_plank = _lms({11: (160, 280), 23: (340, 300), 27: (520, 320)})
    # Sagging hips: hip dropped down to y=390
    sagging_plank = _lms({11: (160, 280), 23: (340, 390), 27: (520, 320)})
    # Piked hips: hip raised up to y=200
    piked_plank = _lms({11: (160, 280), 23: (340, 200), 27: (520, 320)})
    # Standing upright (vertical 180 deg must NOT count as plank!)
    standing = _lms({11: (300, 100), 23: (300, 260), 27: (300, 420)})

    # 1. Standing should NOT accumulate hold time
    r0 = ex.process_frame(standing, timestamp=0.0)
    r1 = ex.process_frame(standing, timestamp=0.4)
    assert r1.plank_aligned is False
    assert r1.hold_duration_sec == 0.0
    assert r1.rep_count is None

    # 2. Hold aligned plank for 1.2 seconds across 4 ticks (dt=0.3 each)
    t = 1.0
    for _ in range(5):
        r_hold = ex.process_frame(aligned_plank, timestamp=t)
        t += 0.3
    assert r_hold.plank_aligned is True
    assert r_hold.hold_duration_sec == pytest.approx(1.2, abs=0.05)
    assert r_hold.rep_count is None
    assert ex.rep_count == 0

    # 3. Hip sag pauses timer & gives sag warning
    r_sag = ex.process_frame(sagging_plank, timestamp=t)
    t += 0.3
    assert r_sag.plank_aligned is False
    assert "sagging" in r_sag.phase.lower()
    assert r_sag.hold_duration_sec == pytest.approx(1.2, abs=0.05)
    assert r_sag.rep_count is None

    # 4. Hip pike pauses timer & gives pike warning
    r_pike = ex.process_frame(piked_plank, timestamp=t)
    assert r_pike.plank_aligned is False
    assert "high" in r_pike.phase.lower()
    assert r_pike.rep_count is None
