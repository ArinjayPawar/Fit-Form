"""Block 107: Atanassov Intuitionistic Fuzzy Inference System (IFIS).

Implements Section 9.5 of FitForm:
For each input x, computes:
- membership degree       mu_A(x) in [0, 1]
- non-membership degree   nu_A(x) in [0, 1]
- hesitation degree       pi_A(x) = 1 - mu_A(x) - nu_A(x)
strictly satisfying 0 <= mu_A(x) + nu_A(x) <= 1.

Incorporates landmark visibility, silhouette quality, image clarity,
and dual-view geometric consistency directly into the hesitation margin pi_A(x),
flagging low-confidence results and recommending image recapture when needed.
"""

from __future__ import annotations

from typing import List, Literal, Tuple
from backend.schemas import (
    AnthropometricIndices,
    IFISAssessment,
    IFISTriplet,
    ImageQualityReport,
    ScanlineMeasurement,
)
from backend.modules.indices import DISCLAIMER_TEXT


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def _trapezoid_membership(x: float, a: float, b: float, c: float, d: float) -> float:
    """Standard trapezoidal fuzzy membership function on [a, b, c, d]."""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / max(b - a, 1e-9)
    return (d - x) / max(d - c, 1e-9)


def _right_shoulder_membership(x: float, a: float, b: float) -> float:
    """Monotonically increasing fuzzy membership from a (0) to b (1)."""
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return (x - a) / max(b - a, 1e-9)


def _left_shoulder_membership(x: float, a: float, b: float) -> float:
    """Monotonically decreasing fuzzy membership from a (1) to b (0)."""
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return (b - x) / max(b - a, 1e-9)


def _build_ifn(
    raw_favorable: float,
    epistemic_hesitation: float,
    boundary_hesitation_scale: float = 0.14,
) -> Tuple[float, float, float]:
    """Convert a crisp favorable membership + epistemic uncertainty into an Atanassov IFN.

    Guarantees:
      0 <= mu <= 1, 0 <= nu <= 1, 0 <= pi <= 1
      0 <= mu + nu <= 1
      pi == 1 - mu - nu (within floating point precision)
    """
    f = _clamp(raw_favorable)
    # Boundary transition adds natural fuzzy hesitation peaking at f = 0.5
    boundary_pi = boundary_hesitation_scale * (1.0 - abs(2.0 * f - 1.0))
    total_pi = _clamp(epistemic_hesitation + (1.0 - epistemic_hesitation) * boundary_pi, 0.02, 0.96)
    certainty = 1.0 - total_pi

    mu = _clamp(certainty * f)
    nu = _clamp(certainty * (1.0 - f))

    # Enforce strict Atanassov constraint mu + nu <= 1
    if mu + nu > 1.0:
        scale = 1.0 / (mu + nu)
        mu *= scale
        nu *= scale

    pi = _clamp(1.0 - mu - nu)
    return mu, nu, pi


def _interpret_triplet(mu: float, nu: float, pi: float) -> str:
    if pi >= 0.42:
        return "Uncertain — Low Image/Detection Confidence"
    if mu - nu >= 0.35:
        return "Favorable / Optimal Zone"
    if mu - nu >= -0.10:
        return "Borderline / Moderate Zone"
    return "Elevated Attention Zone"


def evaluate_ifis(
    indices: AnthropometricIndices,
    front_quality: ImageQualityReport,
    side_quality: ImageQualityReport,
    measurements: dict[str, ScanlineMeasurement],
    sex: Literal["unspecified", "male", "female"] = "unspecified",
) -> IFISAssessment:
    """Run Atanassov Intuitionistic Fuzzy Inference over anthropometric & CV inputs."""
    uncertainty_factors: List[str] = []

    # 1. Compute image-based epistemic hesitation from both views
    avg_quality = 0.5 * (front_quality.quality_score + side_quality.quality_score)
    min_visibility = min(front_quality.landmark_visibility, side_quality.landmark_visibility)

    # Check front/side vertical span consistency & anatomical depth/width plausibility
    span_ratio = min(front_quality.span_px, side_quality.span_px) / max(
        front_quality.span_px, side_quality.span_px, 1.0
    )
    plausibility_penalty = 0.0
    if span_ratio < 0.72:
        plausibility_penalty += 0.14
        uncertainty_factors.append(
            f"Front/side framing height mismatch (span ratio {span_ratio:.2f}; keep camera distance similar)."
        )

    for region_name, m in measurements.items():
        if m.aspect_ratio_b_over_a < 0.32 or m.aspect_ratio_b_over_a > 1.35:
            plausibility_penalty += 0.10
            uncertainty_factors.append(
                f"Unusual depth-to-width ratio at {region_name} ({m.aspect_ratio_b_over_a:.2f}); check clothing/pose alignment."
            )

    for q in (front_quality, side_quality):
        for w in q.warnings:
            uncertainty_factors.append(f"[{q.view.upper()}] {w}")

    # Epistemic hesitation for image-derived measurements
    raw_img_certainty = _clamp(
        0.55 * avg_quality + 0.35 * min_visibility + 0.10 * span_ratio - plausibility_penalty,
        0.08,
        0.96,
    )
    img_hesitation = _clamp(1.0 - raw_img_certainty, 0.04, 0.92)

    # 2. Evaluate each metric's favorable fuzzy membership
    bmi = indices.bmi.value
    whr = indices.whr.value
    whtr = indices.whtr.value
    absi = indices.absi.value
    vtaper = indices.v_taper.value

    # BMI: optimal 18.5-24.9, smooth fade 16.0..18.5 and 24.9..32.0
    # BMI comes from user height/weight (low CV hesitation = 0.06, inherent composition limitation)
    f_bmi = _trapezoid_membership(bmi, 16.0, 18.8, 24.6, 31.5)
    mu_bmi, nu_bmi, pi_bmi = _build_ifn(f_bmi, epistemic_hesitation=0.06, boundary_hesitation_scale=0.12)

    # WHR: sex-aware healthy threshold
    whr_opt_hi = 0.80 if sex == "female" else 0.88 if sex == "male" else 0.85
    whr_risk_hi = 0.94 if sex == "female" else 1.04 if sex == "male" else 0.99
    f_whr = _trapezoid_membership(whr, 0.62, 0.70, whr_opt_hi, whr_risk_hi)
    mu_whr, nu_whr, pi_whr = _build_ifn(f_whr, epistemic_hesitation=img_hesitation)

    # WHtR: optimal 0.40 - 0.505, risk climbs above 0.505..0.64
    f_whtr = _trapezoid_membership(whtr, 0.33, 0.41, 0.505, 0.64)
    mu_whtr, nu_whtr, pi_whtr = _build_ifn(f_whtr, epistemic_hesitation=img_hesitation)

    # ABSI: Krakauer & Krakauer (2012) adult population mean ~0.0808; <=0.0795 favorable, fades to 0.092
    f_absi = _left_shoulder_membership(absi, 0.0795, 0.092)
    mu_absi, nu_absi, pi_absi = _build_ifn(f_absi, epistemic_hesitation=img_hesitation)

    # V-Taper (shoulder_C / waist_C): healthy balanced >=1.20, athletic >=1.36 (male) / >=1.28 (female)
    vt_low = 1.00 if sex == "female" else 1.05
    vt_high = 1.28 if sex == "female" else 1.36
    f_vtaper = _right_shoulder_membership(vtaper, vt_low, vt_high)
    mu_vt, nu_vt, pi_vt = _build_ifn(f_vtaper, epistemic_hesitation=img_hesitation)

    # Image & Detection Reliability itself as a visible IFIS criterion
    mu_cv, nu_cv, pi_cv = _build_ifn(
        raw_img_certainty,
        epistemic_hesitation=_clamp(0.5 * img_hesitation, 0.03, 0.60),
        boundary_hesitation_scale=0.10,
    )

    triplets = [
        IFISTriplet(
            metric="BMI",
            label="Body Mass Index",
            value=bmi,
            mu=round(mu_bmi, 4),
            nu=round(nu_bmi, 4),
            pi=round(pi_bmi, 4),
            score=round(mu_bmi - nu_bmi, 4),
            accuracy=round(mu_bmi + nu_bmi, 4),
            interpretation=_interpret_triplet(mu_bmi, nu_bmi, pi_bmi),
        ),
        IFISTriplet(
            metric="WHR",
            label="Waist-to-Hip Ratio",
            value=whr,
            mu=round(mu_whr, 4),
            nu=round(nu_whr, 4),
            pi=round(pi_whr, 4),
            score=round(mu_whr - nu_whr, 4),
            accuracy=round(mu_whr + nu_whr, 4),
            interpretation=_interpret_triplet(mu_whr, nu_whr, pi_whr),
        ),
        IFISTriplet(
            metric="WHtR",
            label="Waist-to-Height Ratio",
            value=whtr,
            mu=round(mu_whtr, 4),
            nu=round(nu_whtr, 4),
            pi=round(pi_whtr, 4),
            score=round(mu_whtr - nu_whtr, 4),
            accuracy=round(mu_whtr + nu_whtr, 4),
            interpretation=_interpret_triplet(mu_whtr, nu_whtr, pi_whtr),
        ),
        IFISTriplet(
            metric="ABSI",
            label="A Body Shape Index",
            value=absi,
            mu=round(mu_absi, 4),
            nu=round(nu_absi, 4),
            pi=round(pi_absi, 4),
            score=round(mu_absi - nu_absi, 4),
            accuracy=round(mu_absi + nu_absi, 4),
            interpretation=_interpret_triplet(mu_absi, nu_absi, pi_absi),
        ),
        IFISTriplet(
            metric="V-Taper",
            label="V-Taper Ratio",
            value=vtaper,
            mu=round(mu_vt, 4),
            nu=round(nu_vt, 4),
            pi=round(pi_vt, 4),
            score=round(mu_vt - nu_vt, 4),
            accuracy=round(mu_vt + nu_vt, 4),
            interpretation=_interpret_triplet(mu_vt, nu_vt, pi_vt),
        ),
        IFISTriplet(
            metric="CV-Quality",
            label="Dual-View Detection Quality",
            value=round(raw_img_certainty * 100.0, 1),
            mu=round(mu_cv, 4),
            nu=round(nu_cv, 4),
            pi=round(pi_cv, 4),
            score=round(mu_cv - nu_cv, 4),
            accuracy=round(mu_cv + nu_cv, 4),
            interpretation=_interpret_triplet(mu_cv, nu_cv, pi_cv),
        ),
    ]

    # Weighted Intuitionistic Fuzzy Aggregation across the 5 biometric criteria
    weights = {
        "BMI": 0.18,
        "WHR": 0.22,
        "WHtR": 0.26,
        "ABSI": 0.20,
        "V-Taper": 0.14,
    }
    agg_mu = sum(weights[t.metric] * t.mu for t in triplets if t.metric in weights)
    agg_nu = sum(weights[t.metric] * t.nu for t in triplets if t.metric in weights)
    agg_mu = _clamp(agg_mu)
    agg_nu = _clamp(agg_nu)
    if agg_mu + agg_nu > 1.0:
        s = 1.0 / (agg_mu + agg_nu)
        agg_mu *= s
        agg_nu *= s
    agg_pi = _clamp(1.0 - agg_mu - agg_nu)

    atanassov_score = agg_mu - agg_nu  # [-1, 1]
    accuracy_degree = agg_mu + agg_nu  # [0, 1]
    confidence_pct = accuracy_degree * 100.0
    fitness_index = 50.0 * (1.0 + atanassov_score)

    low_confidence = agg_pi >= 0.36 or min_visibility < 0.50 or avg_quality < 0.50
    recapture = agg_pi >= 0.45 or min_visibility < 0.40 or avg_quality < 0.42

    if recapture:
        classification = "Low Confidence — Recapture Recommended"
        summary = (
            f"High intuitionistic hesitation (π = {agg_pi:.2f}) detected due to image or "
            "landmark uncertainty. Recapture well-lit full-body front and side views from "
            "head to heel for reliable anthropometric estimation."
        )
    elif low_confidence:
        classification = "Provisional Assessment (Moderate Hesitation)"
        summary = (
            f"Fitness support index {fitness_index:.1f}/100 with elevated hesitation (π = {agg_pi:.2f}). "
            "Measurements are usable as a rough estimate; improving framing/lighting will tighten confidence."
        )
    elif atanassov_score >= 0.42:
        classification = "Optimal Athletic Balance"
        summary = (
            f"Strong favorable membership (μ = {agg_mu:.2f}, ν = {agg_nu:.2f}, π = {agg_pi:.2f}). "
            "Anthropometric ratios fall comfortably inside balanced fitness bands with high vision certainty."
        )
    elif atanassov_score >= 0.10:
        classification = "Healthy / Balanced Profile"
        summary = (
            f"Favorable membership outweighs risk (μ = {agg_mu:.2f}, ν = {agg_nu:.2f}, π = {agg_pi:.2f}). "
            "Core body proportions are in a healthy general fitness range."
        )
    elif atanassov_score >= -0.22:
        classification = "Moderate / Watch Zone"
        summary = (
            f"Mixed fuzzy membership (μ = {agg_mu:.2f}, ν = {agg_nu:.2f}, π = {agg_pi:.2f}). "
            "One or more body-shape indices sit near boundary thresholds; track trends alongside exercise logs."
        )
    else:
        classification = "Elevated Risk / Attention Recommended"
        summary = (
            f"Non-membership dominates (ν = {agg_nu:.2f}, μ = {agg_mu:.2f}, π = {agg_pi:.2f}). "
            "Estimated body ratios indicate elevated central or mass-shape indices; verify with tape measurements."
        )

    return IFISAssessment(
        triplets=triplets,
        aggregate_mu=round(agg_mu, 4),
        aggregate_nu=round(agg_nu, 4),
        aggregate_pi=round(agg_pi, 4),
        atanassov_score=round(atanassov_score, 4),
        accuracy_degree=round(accuracy_degree, 4),
        fitness_index=round(fitness_index, 1),
        confidence_percent=round(confidence_pct, 1),
        classification=classification,
        low_confidence_flag=low_confidence,
        recapture_recommended=recapture,
        uncertainty_factors=uncertainty_factors,
        summary=summary,
        disclaimer=DISCLAIMER_TEXT,
    )
