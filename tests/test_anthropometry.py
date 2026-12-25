"""Unit tests for Block 105: Dual-View Scale Factors, Arm Isolation & Ramanujan Circumference."""

import math
import pytest

from backend.app import _generate_synthetic_demo_subject
from backend.modules.anthropometry import (
    compute_dual_view_anthropometry,
    ramanujan_ellipse_circumference,
)


def test_ramanujan_circle_and_ellipse_accuracy():
    # Circle of radius 15 cm -> circumference = 2 * pi * 15
    assert ramanujan_ellipse_circumference(15.0, 15.0) == pytest.approx(2.0 * math.pi * 15.0, abs=1e-6)
    # Known ellipse a=15, b=11 -> ~82.165 cm
    assert ramanujan_ellipse_circumference(15.0, 11.0) == pytest.approx(82.165, abs=0.05)


def test_dual_view_recovery_of_ground_truth_circumferences():
    height_cm = 176.0
    sh_w, sh_d = 44.0, 24.0
    wa_w, wa_d = 30.0, 21.0
    hp_w, hp_d = 36.0, 24.0

    f_img, s_img, f_lms, s_lms, f_mask, s_mask = _generate_synthetic_demo_subject(
        height_cm=height_cm,
        weight_kg=72.0,
        shoulder_w_cm=sh_w,
        shoulder_d_cm=sh_d,
        waist_w_cm=wa_w,
        waist_d_cm=wa_d,
        hip_w_cm=hp_w,
        hip_d_cm=hp_d,
    )

    alpha_f, alpha_s, qf, qs, meas, _, _, _, _ = compute_dual_view_anthropometry(
        front_bgr=f_img,
        side_bgr=s_img,
        front_landmarks=f_lms,
        side_landmarks=s_lms,
        front_mask_raw=f_mask,
        side_mask_raw=s_mask,
        height_cm=height_cm,
        render_images=False,
    )

    # Known vertical span in synthetic generator is 592 px => alpha ~= 176/592 = 0.2973 cm/px
    assert alpha_f == pytest.approx(176.0 / 592.0, rel=0.03)
    assert alpha_s == pytest.approx(176.0 / 592.0, rel=0.03)

    expected_sh_c = ramanujan_ellipse_circumference(sh_w / 2.0, sh_d / 2.0)
    expected_wa_c = ramanujan_ellipse_circumference(wa_w / 2.0, wa_d / 2.0)
    expected_hp_c = ramanujan_ellipse_circumference(hp_w / 2.0, hp_d / 2.0)

    # Confirm arm-isolated waist & hip recovery within 5% of exact ground truth
    assert meas["shoulder"].circumference_cm == pytest.approx(expected_sh_c, rel=0.06)
    assert meas["waist"].circumference_cm == pytest.approx(expected_wa_c, rel=0.06)
    assert meas["hip"].circumference_cm == pytest.approx(expected_hp_c, rel=0.06)
    assert meas["waist"].arm_isolation_applied is True
    assert qf.quality_score > 0.70
    assert qs.quality_score > 0.70


def test_sparse_or_blank_mask_triggers_pose_guided_fallback():
    """Even if a browser returns an empty segmentation mask, Block 105 repairs it gracefully."""
    import numpy as np

    f_img, s_img, f_lms, s_lms, _, _ = _generate_synthetic_demo_subject(
        height_cm=176.0, weight_kg=73.5
    )
    blank_f = np.zeros(f_img.shape[:2], dtype=np.uint8)
    blank_s = np.zeros(s_img.shape[:2], dtype=np.uint8)

    alpha_f, alpha_s, qf, qs, meas, ann_f, ann_s, _, _ = compute_dual_view_anthropometry(
        front_bgr=f_img,
        side_bgr=s_img,
        front_landmarks=f_lms,
        side_landmarks=s_lms,
        front_mask_raw=blank_f,
        side_mask_raw=blank_s,
        height_cm=176.0,
        render_images=True,
    )

    assert alpha_f > 0 and alpha_s > 0
    assert 60.0 < meas["waist"].circumference_cm < 120.0
    assert 85.0 < meas["shoulder"].circumference_cm < 145.0
    assert any("pose-guided segmentation fallback" in w for w in qf.warnings)
    assert any("pose-guided segmentation fallback" in w for w in qs.warnings)
    assert ann_f and ann_f.startswith("data:image/png;base64,")
    assert ann_s and ann_s.startswith("data:image/png;base64,")
