"""Block 106: BMI and Anthropometric Body-Ratio Calculation Unit.

Implements exact formulas specified in FitForm Section 9.4:
- BMI = W (kg) / H (m)^2
- WHR = Waist circumference / Hip circumference
- WHtR = Waist circumference / Height
- ABSI = Waist (m) / [BMI^(2/3) * Height (m)^(1/2)]
- V-Taper Ratio = Shoulder circumference / Waist circumference
"""

from __future__ import annotations

from typing import Literal
from backend.schemas import AnthropometricIndices, IndexEvaluation


DISCLAIMER_TEXT = (
    "Estimated computer-vision anthropometric assessment. BMI and derived ratios "
    "do not by themselves describe body composition or provide a medical diagnosis, "
    "and do not replace advice from a qualified health professional."
)


def _categorize_bmi(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal Range"
    if bmi < 30.0:
        return "Overweight"
    return "Obese Range"


def _categorize_whr(whr: float, sex: str) -> str:
    # WHO reference guidance (male: <0.90 low, 0.90-0.99 moderate, >=1.00 elevated;
    # female: <0.80 low, 0.80-0.85 moderate, >0.85 elevated; unspecified: neutral band)
    if sex == "female":
        if whr < 0.80:
            return "Low Risk"
        if whr <= 0.85:
            return "Moderate"
        return "Elevated"
    if sex == "male":
        if whr < 0.90:
            return "Low Risk"
        if whr <= 0.99:
            return "Moderate"
        return "Elevated"
    if whr < 0.85:
        return "Low Risk"
    if whr <= 0.95:
        return "Moderate"
    return "Elevated"


def _categorize_whtr(whtr: float) -> str:
    if whtr < 0.40:
        return "Slim / Under-Threshold"
    if whtr < 0.50:
        return "Healthy Central Ratio"
    if whtr < 0.60:
        return "Increased Central Risk"
    return "Elevated Central Risk"


def _categorize_absi(absi: float) -> str:
    # Krakauer & Krakauer (2012) general adult reference distribution (~0.075-0.083)
    if absi < 0.076:
        return "Low Shape Risk"
    if absi <= 0.082:
        return "Average Shape Profile"
    if absi <= 0.086:
        return "Above-Average Shape Risk"
    return "Elevated Shape Risk"


def _categorize_vtaper(vtaper: float, sex: str) -> str:
    # Circumference ratio (Shoulder_C / Waist_C)
    if sex == "female":
        if vtaper >= 1.32:
            return "Athletic Taper"
        if vtaper >= 1.18:
            return "Balanced Frame"
        return "Straight / Compact Frame"
    if vtaper >= 1.42:
        return "Strong Athletic V-Taper"
    if vtaper >= 1.28:
        return "Athletic Balance"
    if vtaper >= 1.15:
        return "Balanced Frame"
    return "Broad Waist Relative to Shoulders"


def calculate_anthropometric_indices(
    height_cm: float,
    weight_kg: float,
    shoulder_cm: float,
    waist_cm: float,
    hip_cm: float,
    sex: Literal["unspecified", "male", "female"] = "unspecified",
) -> AnthropometricIndices:
    """Compute BMI, WHR, WHtR, ABSI, and V-Taper Ratio per Section 9.4."""
    if height_cm <= 0 or weight_kg <= 0:
        raise ValueError("Height and weight must be positive values.")
    if shoulder_cm <= 0 or waist_cm <= 0 or hip_cm <= 0:
        raise ValueError("Estimated circumferences must be positive values.")

    height_m = height_cm / 100.0
    waist_m = waist_cm / 100.0

    bmi_val = weight_kg / (height_m ** 2)
    whr_val = waist_cm / hip_cm
    whtr_val = waist_cm / height_cm
    absi_val = waist_m / ((bmi_val ** (2.0 / 3.0)) * (height_m ** 0.5))
    vtaper_val = shoulder_cm / waist_cm

    whr_ref = (
        "< 0.80 (Female WHO)"
        if sex == "female"
        else "< 0.90 (Male WHO)"
        if sex == "male"
        else "0.75 – 0.90 (General)"
    )

    return AnthropometricIndices(
        bmi=IndexEvaluation(
            code="BMI",
            name="Body Mass Index",
            value=round(bmi_val, 2),
            unit="kg/m²",
            category=_categorize_bmi(bmi_val),
            reference_range="18.5 – 24.9 kg/m²",
            formula_note="W (kg) / H (m)²",
        ),
        whr=IndexEvaluation(
            code="WHR",
            name="Waist-to-Hip Ratio",
            value=round(whr_val, 3),
            unit="ratio",
            category=_categorize_whr(whr_val, sex),
            reference_range=whr_ref,
            formula_note="Waist circumference / Hip circumference",
        ),
        whtr=IndexEvaluation(
            code="WHtR",
            name="Waist-to-Height Ratio",
            value=round(whtr_val, 3),
            unit="ratio",
            category=_categorize_whtr(whtr_val),
            reference_range="0.40 – 0.49",
            formula_note="Waist circumference / Height",
        ),
        absi=IndexEvaluation(
            code="ABSI",
            name="A Body Shape Index",
            value=round(absi_val, 5),
            unit="m^(11/6)/kg^(2/3)",
            category=_categorize_absi(absi_val),
            reference_range="0.072 – 0.082",
            formula_note="Waist (m) / [BMI^(2/3) × Height (m)^(1/2)]",
        ),
        v_taper=IndexEvaluation(
            code="V-Taper",
            name="V-Taper Ratio",
            value=round(vtaper_val, 3),
            unit="ratio",
            category=_categorize_vtaper(vtaper_val, sex),
            reference_range="1.28 – 1.55 (Athletic)",
            formula_note="Shoulder circumference / Waist circumference",
        ),
        disclaimer=DISCLAIMER_TEXT,
    )
