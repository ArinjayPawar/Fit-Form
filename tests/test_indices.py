"""Unit tests for Block 106: BMI, WHR, WHtR, ABSI, and V-Taper Ratio."""

import math
import pytest
from backend.modules.indices import calculate_anthropometric_indices


def test_exact_index_formulas():
    # Height 175 cm (1.75 m), Weight 70 kg, Shoulder 112 cm, Waist 80 cm, Hip 96 cm
    res = calculate_anthropometric_indices(
        height_cm=175.0,
        weight_kg=70.0,
        shoulder_cm=112.0,
        waist_cm=80.0,
        hip_cm=96.0,
        sex="male",
    )

    expected_bmi = 70.0 / (1.75 ** 2)  # 22.8571
    expected_whr = 80.0 / 96.0         # 0.8333
    expected_whtr = 80.0 / 175.0       # 0.4571
    expected_absi = 0.80 / ((expected_bmi ** (2.0 / 3.0)) * math.sqrt(1.75))
    expected_vtaper = 112.0 / 80.0     # 1.40

    assert res.bmi.value == pytest.approx(expected_bmi, abs=0.02)
    assert res.whr.value == pytest.approx(expected_whr, abs=0.002)
    assert res.whtr.value == pytest.approx(expected_whtr, abs=0.002)
    assert res.absi.value == pytest.approx(expected_absi, abs=0.0001)
    assert res.v_taper.value == pytest.approx(expected_vtaper, abs=0.002)
    assert res.bmi.category == "Normal Range"
    assert res.whr.category == "Low Risk"
    assert res.whtr.category == "Healthy Central Ratio"
    assert "medical diagnosis" in res.disclaimer.lower()


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        calculate_anthropometric_indices(0, 70, 110, 80, 95)
    with pytest.raises(ValueError):
        calculate_anthropometric_indices(175, -5, 110, 80, 95)
    with pytest.raises(ValueError):
        calculate_anthropometric_indices(175, 70, 110, 0, 95)
