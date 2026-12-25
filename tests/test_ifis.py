"""Unit tests for Block 107: Atanassov Intuitionistic Fuzzy Inference System (IFIS)."""

import pytest
from backend.modules.ifis import evaluate_ifis
from backend.modules.indices import calculate_anthropometric_indices
from backend.schemas import ImageQualityReport, ScanlineMeasurement


def _make_quality(view: str, quality: float, vis: float, span: float = 580.0, warnings=None):
    return ImageQualityReport(
        view=view,
        width=480,
        height=720,
        blur_score=quality,
        brightness_score=quality,
        mask_coverage=0.22,
        clipped_edges=[] if quality > 0.5 else ["bottom"],
        landmark_visibility=vis,
        span_px=span,
        y_top_px=60.0,
        y_heel_px=60.0 + span,
        scale_cm_per_px=175.0 / span,
        quality_score=quality,
        warnings=warnings or [],
    )


def _make_measurements():
    return {
        "shoulder": ScanlineMeasurement(
            region="shoulder", front_y_px=180, side_y_px=180,
            front_x_start=160, front_x_end=320, side_x_start=200, side_x_end=280,
            front_width_px=160, side_depth_px=80, front_width_cm=45.0, side_depth_cm=24.0,
            semi_axis_a_cm=22.5, semi_axis_b_cm=12.0, circumference_cm=110.8,
            circumference_in=43.6, aspect_ratio_b_over_a=0.533,
        ),
        "waist": ScanlineMeasurement(
            region="waist", front_y_px=310, side_y_px=310,
            front_x_start=190, front_x_end=290, side_x_start=205, side_x_end=275,
            front_width_px=100, side_depth_px=70, front_width_cm=30.0, side_depth_cm=21.0,
            semi_axis_a_cm=15.0, semi_axis_b_cm=10.5, circumference_cm=80.6,
            circumference_in=31.7, aspect_ratio_b_over_a=0.70,
        ),
        "hip": ScanlineMeasurement(
            region="hip", front_y_px=390, side_y_px=390,
            front_x_start=180, front_x_end=300, side_x_start=200, side_x_end=280,
            front_width_px=120, side_depth_px=80, front_width_cm=35.5, side_depth_cm=24.0,
            semi_axis_a_cm=17.75, semi_axis_b_cm=12.0, circumference_cm=94.2,
            circumference_in=37.1, aspect_ratio_b_over_a=0.676,
        ),
    }


def test_atanassov_invariants_high_quality():
    idx = calculate_anthropometric_indices(175.0, 70.0, 110.8, 80.6, 94.2, sex="male")
    res = evaluate_ifis(
        idx,
        _make_quality("front", 0.94, 0.95),
        _make_quality("side", 0.92, 0.93),
        _make_measurements(),
        sex="male",
    )

    for t in res.triplets:
        assert 0.0 <= t.mu <= 1.0
        assert 0.0 <= t.nu <= 1.0
        assert 0.0 <= t.pi <= 1.0
        assert t.mu + t.nu <= 1.0 + 1e-6
        assert t.mu + t.nu + t.pi == pytest.approx(1.0, abs=1e-3)

    assert res.aggregate_mu + res.aggregate_nu <= 1.0 + 1e-6
    assert res.aggregate_mu + res.aggregate_nu + res.aggregate_pi == pytest.approx(1.0, abs=1e-3)
    assert res.low_confidence_flag is False
    assert res.recapture_recommended is False
    assert res.aggregate_mu > res.aggregate_nu


def test_low_image_quality_escalates_hesitation_and_recapture():
    idx = calculate_anthropometric_indices(175.0, 70.0, 110.8, 80.6, 94.2, sex="male")
    res = evaluate_ifis(
        idx,
        _make_quality("front", 0.25, 0.30, warnings=["Blurry front image"]),
        _make_quality("side", 0.28, 0.32, warnings=["Heel landmarks occluded"]),
        _make_measurements(),
        sex="male",
    )

    assert res.aggregate_pi >= 0.45
    assert res.low_confidence_flag is True
    assert res.recapture_recommended is True
    assert "Recapture" in res.classification
    assert len(res.uncertainty_factors) >= 2
