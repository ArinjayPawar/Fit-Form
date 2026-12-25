"""End-to-end integration tests for FitForm FastAPI REST & WebSocket endpoints."""

import math
from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)


def test_health_and_architecture_blocks():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True

    arch = client.get("/api/architecture")
    assert arch.status_code == 200
    numerals = [b["numeral"] for b in arch.json()["blocks"]]
    assert numerals == list(range(100, 111))

    # Multi-page HTML routes & local Three.js / MediaPipe assets
    for route in ("/", "/workout", "/scan", "/report", "/favicon.ico"):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"


def test_anthropometry_demo_athletic_and_high_uncertainty():
    r1 = client.post(
        "/api/anthropometry/demo",
        data={"height_cm": "176", "weight_kg": "73.5", "sex": "male", "profile": "athletic"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert set(d1["measurements"].keys()) == {"shoulder", "waist", "hip"}
    assert d1["ifis"]["recapture_recommended"] is False
    assert d1["annotated_front_b64"].startswith("data:image/png;base64,")

    r2 = client.post(
        "/api/anthropometry/demo",
        data={"height_cm": "176", "weight_kg": "73.5", "sex": "male", "profile": "high_uncertainty"},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["ifis"]["aggregate_pi"] > d1["ifis"]["aggregate_pi"]
    assert d2["ifis"]["low_confidence_flag"] is True


def test_stereo_endpoints_and_demo_triangulate():
    r = client.post("/api/stereo/load-sample")
    assert r.status_code == 200
    assert r.json()["active"] is True

    tri = client.post("/api/stereo/demo-triangulate?exercise=squat&phase_t=0.5")
    assert tri.status_code == 200
    body = tri.json()
    assert body["active"] is True
    assert body["reconstructed_count"] >= 10
    assert body["mean_reprojection_error_px"] < 0.2

    clr = client.post("/api/stereo/clear")
    assert clr.status_code == 200
    assert clr.json()["active"] is False


def test_websocket_exercise_squat_and_plank_and_combined_report():
    def _knee_lms(deg: float):
        rad = math.radians(deg)
        hx = 300.0 - 100.0 * math.sin(rad)
        hy = 300.0 + 100.0 * math.cos(rad)
        pts = {11: (hx, hy - 110), 23: (hx, hy), 25: (300, 300), 27: (300, 400)}
        return [
            {"index": i, "name": f"lm_{i}", "x": x / 640, "y": y / 480, "z": 0.0, "visibility": 0.96, "px": x, "py": y}
            for i, (x, y) in pts.items()
        ]

    with client.websocket_connect("/ws/exercise") as ws:
        # 1. Squat cycle
        ws.send_json({"type": "config", "exercise": "squat"})
        assert ws.receive_json()["type"] == "configured"
        for t, ang in enumerate([170, 90, 85, 85, 165, 170, 170]):
            ws.send_json({"type": "landmarks", "side_landmarks": _knee_lms(ang), "timestamp": t * 0.2})
            msg = ws.receive_json()
            assert msg["type"] == "analysis"
        assert msg["data"]["rep_count"] == 1

        ws.send_json({"type": "save_session"})
        saved = ws.receive_json()
        assert saved["type"] == "session_saved"
        assert saved["session"]["rep_count"] == 1

        # 2. Plank time-hold cycle (rep_count MUST stay None)
        ws.send_json({"type": "config", "exercise": "plank"})
        assert ws.receive_json()["type"] == "configured"
        plank_lms = [
            {"index": 11, "name": "left_shoulder", "x": 160 / 640, "y": 280 / 480, "z": 0.0, "visibility": 0.96, "px": 160, "py": 280},
            {"index": 23, "name": "left_hip", "x": 340 / 640, "y": 300 / 480, "z": 0.0, "visibility": 0.96, "px": 340, "py": 300},
            {"index": 27, "name": "left_ankle", "x": 520 / 640, "y": 320 / 480, "z": 0.0, "visibility": 0.96, "px": 520, "py": 320},
        ]
        for k in range(5):
            ws.send_json({"type": "landmarks", "side_landmarks": plank_lms, "timestamp": 10.0 + k * 0.3})
            pmsg = ws.receive_json()
        assert pmsg["data"]["is_plank"] is True
        assert pmsg["data"]["rep_count"] is None
        assert pmsg["data"]["hold_duration_sec"] > 0.9

        ws.send_json({"type": "save_session"})
        psaved = ws.receive_json()
        assert psaved["session"]["rep_count"] is None

    # 3. Verify Block 110 Combined Report unites Anthropometry + Exercise sessions
    rpt = client.get("/api/report/combined")
    assert rpt.status_code == 200
    data = rpt.json()
    assert data["anthropometry"] is not None
    assert len(data["exercise_sessions"]) >= 2
