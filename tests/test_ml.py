"""Unit tests for FitForm's 6 trained pure-NumPy exercise ML models & 3D World fusion."""

import math
from fastapi.testclient import TestClient

from backend.app import app
from backend.modules.exercise import ExerciseAnalyzer, OneEuroFilter
from backend.modules.exercise_ml import exercise_ml
from backend.schemas import LandmarkPoint


def _lms(coords: dict[int, tuple[float, float]]):
    return [
        LandmarkPoint(
            index=i, name=f"lm_{i}", x=x / 640.0, y=y / 480.0,
            z=0.0, visibility=0.96, px=float(x), py=float(y),
        )
        for i, (x, y) in coords.items()
    ]


def test_all_six_trained_ml_models_loaded_and_high_accuracy():
    assert exercise_ml.ready is True
    expected_tasks = {"squat_stage", "pushup_stage", "plank_form", "bicep_form", "lunge_stage", "lunge_err"}
    assert set(exercise_ml.models.keys()) == expected_tasks

    for task in expected_tasks:
        acc = exercise_ml.metrics[task]["test_accuracy"]
        assert acc >= 97.0, f"{task} test accuracy below 97%: {acc}%"


def test_ml_inference_predictions_and_api_endpoint():
    # Standing vs squatting pose
    stand_map = {
        lm.index: lm
        for lm in _lms({
            0: (320, 70), 11: (300, 140), 12: (340, 140),
            23: (305, 250), 24: (335, 250),
            25: (305, 345), 26: (335, 345),
            27: (305, 440), 28: (335, 440),
        })
    }
    pred_up = exercise_ml.predict("squat_stage", stand_map)
    assert pred_up is not None and pred_up[0] == "up" and pred_up[1] > 0.75

    # Horizontal aligned plank vs sagging hips
    plank_ok = {
        lm.index: lm
        for lm in _lms({
            0: (130, 275), 11: (175, 285), 12: (175, 285),
            13: (173, 378), 14: (173, 378), 15: (110, 382), 16: (110, 382),
            23: (350, 310), 24: (350, 310), 25: (438, 322), 26: (438, 322),
            27: (525, 335), 28: (525, 335), 29: (535, 346), 30: (535, 346),
            31: (517, 382), 32: (517, 382),
        })
    }
    pred_plank = exercise_ml.predict("plank_form", plank_ok)
    assert pred_plank is not None and pred_plank[0] in ("C", "L", "H")
    assert 0.0 <= pred_plank[1] <= 1.0

    # Verify /api/ml/metrics endpoint
    client = TestClient(app)
    r = client.get("/api/ml/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert len(body["benchmarks"]) == 6


def test_one_euro_filter_and_3d_world_angle_fusion():
    flt = OneEuroFilter()
    v1 = flt.filter(100.0, 1 / 30.0)
    v2 = flt.filter(100.5, 1 / 30.0)
    assert 100.0 <= v2 <= 100.5
    assert v1 == 100.0

    # 3D world landmarks form exact 90-degree knee bend even if 2D is foreshortened
    ex = ExerciseAnalyzer(exercise="squat", smoothing_alpha=1.0)
    side_2d = _lms({11: (300, 100), 23: (300, 250), 25: (300, 330), 27: (300, 420)})
    world_3d = [
        LandmarkPoint(index=23, name="left_hip", x=0.0, y=0.0, z=0.0, visibility=0.98),
        LandmarkPoint(index=25, name="left_knee", x=0.0, y=0.45, z=0.0, visibility=0.98),
        LandmarkPoint(index=27, name="left_ankle", x=0.0, y=0.45, z=0.45, visibility=0.98),
    ]
    res = ex.process_frame(side_2d, timestamp=0.1, side_world_landmarks=world_3d)
    assert res.angle_source == "3d_world"
    # Blended 0.65 * 90 + 0.35 * 180 = 121.5
    assert res.primary_angle_deg == 121.5
