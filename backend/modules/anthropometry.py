"""Block 105: Dual-View Anthropometry Measurement Unit.

Implements Sections 9.2 and 9.3 of FitForm:
- Pixel-to-centimetre scale estimation from top-of-head to heel:
      alpha_F = H / (y_heel,F - y_top,F)
      alpha_S = H / (y_heel,S - y_top,S)
- Anatomical horizontal scanlines for shoulder, waist, and hip using pose landmarks
  and body silhouette masks (M_F, M_S) with front-view arm isolation.
- Elliptical semi-axes and Ramanujan's circumference approximation:
      a_k = 0.5 * alpha_F * front_width_k
      b_k = 0.5 * alpha_S * side_depth_k
      C_k = pi * [3(a_k + b_k) - sqrt((3a_k + b_k)(a_k + 3b_k))]
"""

from __future__ import annotations

import base64
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.schemas import ImageQualityReport, LandmarkPoint, ScanlineMeasurement

# MediaPipe Pose Landmark indices
LM_NOSE = 0
LM_LEFT_EYE = 2
LM_RIGHT_EYE = 5
LM_LEFT_EAR = 7
LM_RIGHT_EAR = 8
LM_LEFT_SHOULDER = 11
LM_RIGHT_SHOULDER = 12
LM_LEFT_ELBOW = 13
LM_RIGHT_ELBOW = 14
LM_LEFT_WRIST = 15
LM_RIGHT_WRIST = 16
LM_LEFT_HIP = 23
LM_RIGHT_HIP = 24
LM_LEFT_KNEE = 25
LM_RIGHT_KNEE = 26
LM_LEFT_ANKLE = 27
LM_RIGHT_ANKLE = 28
LM_LEFT_HEEL = 29
LM_RIGHT_HEEL = 30
LM_LEFT_FOOT = 31
LM_RIGHT_FOOT = 32

SKELETON_EDGES = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def ramanujan_ellipse_circumference(a_cm: float, b_cm: float) -> float:
    """Ramanujan's ellipse perimeter approximation (Section 9.3)."""
    if a_cm <= 0.0 or b_cm <= 0.0:
        raise ValueError("Ellipse semi-axes must be positive.")
    term = 3.0 * (a_cm + b_cm) - math.sqrt((3.0 * a_cm + b_cm) * (a_cm + 3.0 * b_cm))
    return math.pi * term


def clean_silhouette_mask(mask: np.ndarray) -> np.ndarray:
    """Keep largest foreground connected component and fill small interior holes."""
    binary = (mask > 127).astype(np.uint8) * 255
    if binary.sum() == 0:
        return binary

    k_size = max(3, int(min(binary.shape[:2]) * 0.006) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return cleaned

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    result = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    return result


def _lm_by_idx(landmarks: List[LandmarkPoint]) -> Dict[int, LandmarkPoint]:
    return {lm.index: lm for lm in landmarks}


def _avg_visible_point(
    lm_map: Dict[int, LandmarkPoint],
    indices: List[int],
    min_vis: float = 0.25,
) -> Optional[Tuple[float, float, float]]:
    pts = [lm_map[i] for i in indices if i in lm_map and lm_map[i].visibility >= min_vis]
    if not pts:
        pts = [lm_map[i] for i in indices if i in lm_map]
    if not pts:
        return None
    w_sum = sum(max(p.visibility, 0.05) for p in pts)
    px = sum(p.px * max(p.visibility, 0.05) for p in pts) / w_sum
    py = sum(p.py * max(p.visibility, 0.05) for p in pts) / w_sum
    vis = sum(p.visibility for p in pts) / len(pts)
    return px, py, vis


def _find_contiguous_runs(row_binary: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (x_start, x_end) inclusive foreground segments on a 1D binary row."""
    idx = np.where(row_binary > 0)[0]
    if idx.size == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, splits)
    return [(int(g[0]), int(g[-1])) for g in groups if g.size > 0]


def _pick_torso_run(
    row_binary: np.ndarray,
    center_x: float,
    min_x_clamp: Optional[float] = None,
    max_x_clamp: Optional[float] = None,
) -> Tuple[int, int, bool]:
    """Select the foreground run corresponding to the torso around center_x.

    Returns (x_start, x_end, arm_isolation_applied).
    """
    runs = _find_contiguous_runs(row_binary)
    if not runs:
        return int(center_x), int(center_x), False

    arm_isolated = len(runs) > 1
    # Prefer the run containing center_x; else the run nearest to center_x
    containing = [r for r in runs if r[0] <= center_x <= r[1]]
    if containing:
        x0, x1 = containing[0]
    else:
        x0, x1 = min(runs, key=lambda r: min(abs(r[0] - center_x), abs(r[1] - center_x)))

    if min_x_clamp is not None and x0 < min_x_clamp:
        x0 = int(round(min_x_clamp))
        arm_isolated = True
    if max_x_clamp is not None and x1 > max_x_clamp:
        x1 = int(round(max_x_clamp))
        arm_isolated = True

    if x1 < x0:
        x0, x1 = int(center_x), int(center_x)

    return x0, x1, arm_isolated


def _measure_band_span(
    mask: np.ndarray,
    y_center: int,
    center_x: float,
    half_band: int = 2,
    min_x_clamp: Optional[float] = None,
    max_x_clamp: Optional[float] = None,
) -> Tuple[int, int, float, bool]:
    """Measure median contiguous horizontal span across [y_center-half_band .. y_center+half_band]."""
    h, _ = mask.shape[:2]
    y0 = max(0, y_center - half_band)
    y1 = min(h - 1, y_center + half_band)
    starts, ends, widths = [], [], []
    isolated_any = False

    for y in range(y0, y1 + 1):
        xs, xe, iso = _pick_torso_run(mask[y], center_x, min_x_clamp, max_x_clamp)
        w = float(xe - xs)
        if w > 0:
            starts.append(xs)
            ends.append(xe)
            widths.append(w)
            isolated_any = isolated_any or iso

    if not widths:
        return int(center_x), int(center_x), 0.0, isolated_any

    med_idx = int(np.argsort(widths)[len(widths) // 2])
    return starts[med_idx], ends[med_idx], widths[med_idx], isolated_any


def estimate_view_scale_and_quality(
    view: str,
    image_bgr: np.ndarray,
    landmarks: List[LandmarkPoint],
    mask: np.ndarray,
    height_cm: float,
) -> Tuple[float, float, float, ImageQualityReport]:
    """Compute y_top, y_heel, alpha (cm/px), and vision quality metrics for one view."""
    h, w = image_bgr.shape[:2]
    lm_map = _lm_by_idx(landmarks)
    warnings: List[str] = []

    # 1. Image clarity (Laplacian variance) & brightness
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_score = min(1.0, lap_var / 140.0)
    if blur_score < 0.35:
        warnings.append("Image appears soft or motion-blurred.")

    mean_luma = float(np.mean(gray)) / 255.0
    # Ideal brightness centered around [0.22, 0.82]
    if 0.22 <= mean_luma <= 0.82:
        brightness_score = 1.0
    elif mean_luma < 0.22:
        brightness_score = max(0.15, mean_luma / 0.22)
        warnings.append("Image is underexposed / dark; increase ambient lighting.")
    else:
        brightness_score = max(0.15, (1.0 - mean_luma) / 0.18)
        warnings.append("Image is overexposed / washed out.")

    # 2. Silhouette coverage & boundary clipping
    fg_pixels = int(np.count_nonzero(mask))
    mask_coverage = fg_pixels / float(max(h * w, 1))
    clipped_edges: List[str] = []
    if np.count_nonzero(mask[0:2, :]) > max(5, int(w * 0.015)):
        clipped_edges.append("top")
        warnings.append("Top of head may be clipped at upper frame edge.")
    if np.count_nonzero(mask[h - 2 : h, :]) > max(5, int(w * 0.02)):
        clipped_edges.append("bottom")
        warnings.append("Feet/heels touch lower frame edge; step slightly back.")
    if np.count_nonzero(mask[:, 0:2]) > max(5, int(h * 0.04)):
        clipped_edges.append("left")
    if np.count_nonzero(mask[:, w - 2 : w]) > max(5, int(h * 0.04)):
        clipped_edges.append("right")

    if mask_coverage < 0.04:
        warnings.append("Subject silhouette is very small in frame; move closer.")
    elif mask_coverage > 0.72:
        warnings.append("Subject fills too much of frame or background bled into mask.")

    # 3. Key landmark visibility
    key_indices = [
        LM_NOSE,
        LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER,
        LM_LEFT_HIP, LM_RIGHT_HIP,
        LM_LEFT_KNEE, LM_RIGHT_KNEE,
        LM_LEFT_ANKLE, LM_RIGHT_ANKLE,
        LM_LEFT_HEEL, LM_RIGHT_HEEL,
    ]
    if view == "side":
        # In side view, one side of the body faces the camera and is naturally more visible
        left_side = [lm_map[i].visibility for i in [11, 23, 25, 27, 29] if i in lm_map]
        right_side = [lm_map[i].visibility for i in [12, 24, 26, 28, 30] if i in lm_map]
        dominant = left_side if (sum(left_side) >= sum(right_side)) else right_side
        nose_vis = [lm_map[LM_NOSE].visibility] if LM_NOSE in lm_map else []
        vis_vals = dominant + nose_vis
    else:
        vis_vals = [lm_map[i].visibility for i in key_indices if i in lm_map]

    landmark_visibility = float(np.mean(vis_vals)) if vis_vals else 0.0
    if landmark_visibility < 0.55:
        warnings.append("Key body landmarks have low detection visibility.")

    # 4. Determine y_top (top of head) and y_heel (heel level)
    fg_ys = np.where(mask.any(axis=1))[0]
    if fg_ys.size < 20:
        raise ValueError(f"Could not extract full-body silhouette in {view} image.")

    mask_top_y = float(fg_ys[0])
    mask_bottom_y = float(fg_ys[-1])

    # Refine y_top around head x-column if head landmarks exist
    head_pt = _avg_visible_point(lm_map, [LM_NOSE, LM_LEFT_EYE, LM_RIGHT_EYE, LM_LEFT_EAR, LM_RIGHT_EAR])
    y_top_px = mask_top_y
    if head_pt is not None:
        hx, hy, hvis = head_pt
        band_half = max(12, int(w * 0.14))
        x_lo = max(0, int(hx) - band_half)
        x_hi = min(w, int(hx) + band_half)
        head_ys = np.where(mask[:, x_lo:x_hi].any(axis=1))[0]
        if head_ys.size > 0 and head_ys[0] <= hy:
            y_top_px = float(head_ys[0])

    # Determine y_heel from heel landmarks validated against silhouette bottom
    heel_pts = [lm_map[i] for i in (LM_LEFT_HEEL, LM_RIGHT_HEEL) if i in lm_map and lm_map[i].visibility >= 0.40]
    if heel_pts:
        lm_heel_y = float(max(p.py for p in heel_pts))
        # Blend lightly with mask bottom if close, else trust mask bottom if landmark drifted outside image
        if 0 <= lm_heel_y < h and abs(mask_bottom_y - lm_heel_y) <= 0.08 * h:
            y_heel_px = 0.55 * lm_heel_y + 0.45 * mask_bottom_y
        elif y_top_px + 40 < lm_heel_y < h:
            y_heel_px = lm_heel_y
        else:
            y_heel_px = mask_bottom_y
    else:
        warnings.append("Heel landmarks partially occluded; using silhouette base for height scale.")
        y_heel_px = mask_bottom_y

    span_px = max(y_heel_px - y_top_px, 1.0)
    if span_px < max(40.0, 0.25 * h):
        warnings.append("Detected vertical body span is unusually short; verify full head-to-heel framing.")

    alpha_cm_per_px = height_cm / span_px

    # Composite quality score in [0, 1]
    clip_penalty = 0.14 * len(clipped_edges)
    cov_score = 1.0 if 0.07 <= mask_coverage <= 0.58 else 0.55
    span_score = 1.0 if span_px >= 0.45 * h else max(0.30, span_px / (0.45 * h))
    quality_score = max(
        0.05,
        min(
            1.0,
            0.35 * landmark_visibility
            + 0.22 * blur_score
            + 0.13 * brightness_score
            + 0.15 * cov_score
            + 0.15 * span_score
            - clip_penalty,
        ),
    )

    quality = ImageQualityReport(
        view=view,  # type: ignore[arg-type]
        width=w,
        height=h,
        blur_score=round(blur_score, 3),
        brightness_score=round(brightness_score, 3),
        mask_coverage=round(mask_coverage, 4),
        clipped_edges=clipped_edges,
        landmark_visibility=round(landmark_visibility, 3),
        span_px=round(span_px, 2),
        y_top_px=round(y_top_px, 2),
        y_heel_px=round(y_heel_px, 2),
        scale_cm_per_px=round(alpha_cm_per_px, 5),
        quality_score=round(quality_score, 3),
        warnings=warnings,
    )
    return y_top_px, y_heel_px, alpha_cm_per_px, quality


def _locate_anatomical_rows(
    lm_map: Dict[int, LandmarkPoint],
    y_top: float,
    y_heel: float,
    img_h: int,
    img_w: int,
    view: str,
) -> Tuple[int, int, int, float, float]:
    """Return (y_shoulder, y_waist_nom, y_hip, x_shoulder_mid, x_hip_mid)."""
    span = max(y_heel - y_top, 1.0)
    sh = _avg_visible_point(lm_map, [LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER], min_vis=0.25)
    hp = _avg_visible_point(lm_map, [LM_LEFT_HIP, LM_RIGHT_HIP], min_vis=0.25)

    if sh is not None and hp is not None and (hp[1] - sh[1]) > 0.12 * span:
        x_sh, y_sh = sh[0], sh[1]
        x_hp, y_hp = hp[0], hp[1]
    else:
        # Proportional anthropometric fallback (Vitruvian ratios)
        x_sh = img_w * 0.5
        x_hp = img_w * 0.5
        y_sh = y_top + 0.185 * span
        y_hp = y_top + 0.515 * span

    y_sh_i = int(np.clip(round(y_sh), 2, img_h - 3))
    y_hp_i = int(np.clip(round(y_hp), y_sh_i + 6, img_h - 3))
    y_waist_i = int(np.clip(round(y_sh + 0.62 * (y_hp - y_sh)), y_sh_i + 3, y_hp_i - 2))
    return y_sh_i, y_waist_i, y_hp_i, x_sh, x_hp


def _front_arm_clamp_bounds(
    lm_map: Dict[int, LandmarkPoint],
    y_row: int,
    region: str,
    x_center: float,
    y_sh: int,
    y_hp: int,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute anatomical horizontal clamp bounds on front view to exclude pressed arms."""
    if LM_LEFT_SHOULDER not in lm_map or LM_RIGHT_SHOULDER not in lm_map:
        return None, None

    sh_xs = sorted([lm_map[LM_LEFT_SHOULDER].px, lm_map[LM_RIGHT_SHOULDER].px])
    sh_span = max(sh_xs[1] - sh_xs[0], 10.0)

    if region == "shoulder":
        # Allow outer deltoids (~1.36x acromion-to-acromion span), preventing T-pose outstretched arms
        half_max = 0.72 * sh_span
        return x_center - half_max, x_center + half_max

    if LM_LEFT_HIP in lm_map and LM_RIGHT_HIP in lm_map:
        hp_xs = sorted([lm_map[LM_LEFT_HIP].px, lm_map[LM_RIGHT_HIP].px])
        hp_span = max(hp_xs[1] - hp_xs[0], 10.0)
    else:
        hp_span = 0.78 * sh_span

    # Check if elbows/wrists hang down near waist/hip level
    arm_left_candidates = []
    arm_right_candidates = []
    for idx in (LM_LEFT_ELBOW, LM_RIGHT_ELBOW, LM_LEFT_WRIST, LM_RIGHT_WRIST):
        if idx in lm_map and lm_map[idx].visibility >= 0.35:
            pt = lm_map[idx]
            if abs(pt.py - y_row) <= max(25.0, 0.32 * (y_hp - y_sh)):
                if pt.px < x_center:
                    arm_left_candidates.append(pt.px)
                else:
                    arm_right_candidates.append(pt.px)

    if region == "waist":
        # Anatomical waist half-width typically bounded by ~0.58 * shoulder_span or 0.95 * hip_span
        max_half = max(0.58 * sh_span, 0.92 * hp_span)
        lo = x_center - max_half
        hi = x_center + max_half
        if arm_left_candidates:
            # Keep inward of inner arm centerline when arms sit alongside waist
            arm_x = max(arm_left_candidates)
            if arm_x < x_center - 0.28 * sh_span:
                lo = max(lo, arm_x + 0.08 * sh_span)
        if arm_right_candidates:
            arm_x = min(arm_right_candidates)
            if arm_x > x_center + 0.28 * sh_span:
                hi = min(hi, arm_x - 0.08 * sh_span)
        return lo, hi

    if region == "hip":
        # Hip outer trochanter span is wider than hip joint landmarks (~1.85x hip joint span)
        max_half = max(0.68 * sh_span, 1.08 * hp_span)
        lo = x_center - max_half
        hi = x_center + max_half
        if arm_left_candidates:
            arm_x = max(arm_left_candidates)
            if arm_x < x_center - 0.38 * sh_span:
                lo = max(lo, arm_x + 0.06 * sh_span)
        if arm_right_candidates:
            arm_x = min(arm_right_candidates)
            if arm_x > x_center + 0.38 * sh_span:
                hi = min(hi, arm_x - 0.06 * sh_span)
        return lo, hi

    return None, None


def _encode_png_b64(image_bgr: np.ndarray, max_dim: int = 900) -> str:
    h, w = image_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_annotated_view(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    landmarks: List[LandmarkPoint],
    measurements: Dict[str, ScanlineMeasurement],
    y_top: float,
    y_heel: float,
    alpha_cm_per_px: float,
    height_cm: float,
    view: str,
) -> Tuple[str, str]:
    """Render annotated measurement overlay and silhouette preview images as base64 PNGs."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]

    # 1. Soft translucent silhouette tint + bright contour outline
    tint = np.zeros_like(vis)
    tint[mask > 127] = (90, 210, 255) if view == "front" else (110, 240, 175)
    vis = cv2.addWeighted(vis, 0.84, tint, 0.16, 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 229, 255) if view == "front" else (80, 255, 160), 2)

    # 2. Draw pose skeleton softly
    lm_map = _lm_by_idx(landmarks)
    for a, b in SKELETON_EDGES:
        if a in lm_map and b in lm_map and lm_map[a].visibility > 0.3 and lm_map[b].visibility > 0.3:
            p1 = (int(lm_map[a].px), int(lm_map[a].py))
            p2 = (int(lm_map[b].px), int(lm_map[b].py))
            cv2.line(vis, p1, p2, (190, 200, 215), 2, cv2.LINE_AA)
    for lm in landmarks:
        if lm.visibility > 0.35:
            cv2.circle(vis, (int(lm.px), int(lm.py)), 3, (255, 255, 255), -1, cv2.LINE_AA)

    # 3. Draw vertical height calibration bracket (y_top to y_heel)
    bx = max(18, int(w * 0.06))
    yt_i = int(np.clip(y_top, 0, h - 1))
    yh_i = int(np.clip(y_heel, 0, h - 1))
    cv2.line(vis, (bx, yt_i), (bx, yh_i), (240, 240, 255), 2, cv2.LINE_AA)
    cv2.line(vis, (bx - 8, yt_i), (bx + 18, yt_i), (240, 240, 255), 2, cv2.LINE_AA)
    cv2.line(vis, (bx - 8, yh_i), (bx + 18, yh_i), (240, 240, 255), 2, cv2.LINE_AA)

    # 4. Draw anatomical scanlines (Shoulder=Cyan, Waist=Amber, Hip=Coral)
    colors = {
        "shoulder": (255, 229, 0),   # BGR cyan
        "waist": (0, 179, 255),      # BGR amber
        "hip": (109, 77, 255),       # BGR crimson-coral
    }
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_txt = max(0.45, min(0.75, w / 950.0))

    for region in ("shoulder", "waist", "hip"):
        m = measurements[region]
        col = colors[region]
        if view == "front":
            y_px = m.front_y_px
            xs, xe = m.front_x_start, m.front_x_end
            val_cm = m.front_width_cm
            tag = f"{region.upper()} W: {val_cm:.1f} cm"
        else:
            y_px = m.side_y_px
            xs, xe = m.side_x_start, m.side_x_end
            val_cm = m.side_depth_cm
            tag = f"{region.upper()} D: {val_cm:.1f} cm"

        # Dashed full-width reference guide
        for gx in range(0, w, 14):
            cv2.line(vis, (gx, y_px), (min(w - 1, gx + 6), y_px), col, 1, cv2.LINE_AA)
        # Solid caliper span
        cv2.line(vis, (xs, y_px), (xe, y_px), col, 4, cv2.LINE_AA)
        cv2.circle(vis, (xs, y_px), 5, col, -1, cv2.LINE_AA)
        cv2.circle(vis, (xe, y_px), 5, col, -1, cv2.LINE_AA)

        # Label pill
        (tw, th), _ = cv2.getTextSize(tag, font, scale_txt, 2)
        tx = int(np.clip(xs, 12, max(12, w - tw - 16)))
        ty = max(th + 10, y_px - 10)
        cv2.rectangle(vis, (tx - 5, ty - th - 5), (tx + tw + 5, ty + 4), (15, 18, 26), -1)
        cv2.rectangle(vis, (tx - 5, ty - th - 5), (tx + tw + 5, ty + 4), col, 1)
        cv2.putText(vis, tag, (tx, ty), font, scale_txt, col, 2, cv2.LINE_AA)

    # Top header banner
    banner = f"{view.upper()} VIEW | H={height_cm:.1f}cm | alpha={alpha_cm_per_px:.4f} cm/px"
    cv2.rectangle(vis, (0, 0), (w, 34), (12, 15, 22), -1)
    cv2.putText(vis, banner, (12, 23), font, 0.56, (235, 240, 250), 1, cv2.LINE_AA)

    # Silhouette mask preview
    sil = np.zeros((h, w, 3), dtype=np.uint8)
    sil[:, :] = (16, 20, 28)
    sil[mask > 127] = (230, 242, 255) if view == "front" else (210, 255, 232)
    for region in ("shoulder", "waist", "hip"):
        m = measurements[region]
        col = colors[region]
        y_px = m.front_y_px if view == "front" else m.side_y_px
        xs = m.front_x_start if view == "front" else m.side_x_start
        xe = m.front_x_end if view == "front" else m.side_x_end
        cv2.line(sil, (xs, y_px), (xe, y_px), col, 4)

    return _encode_png_b64(vis), _encode_png_b64(sil)


def compute_dual_view_anthropometry(
    front_bgr: np.ndarray,
    side_bgr: np.ndarray,
    front_landmarks: List[LandmarkPoint],
    side_landmarks: List[LandmarkPoint],
    front_mask_raw: np.ndarray,
    side_mask_raw: np.ndarray,
    height_cm: float,
    render_images: bool = True,
) -> Tuple[
    float,
    float,
    ImageQualityReport,
    ImageQualityReport,
    Dict[str, ScanlineMeasurement],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
]:
    """Execute full Block 105 dual-view elliptical anthropometry pipeline."""
    if height_cm < 80.0 or height_cm > 260.0:
        raise ValueError("Height must be between 80 cm and 260 cm.")

    front_mask = clean_silhouette_mask(front_mask_raw)
    side_mask = clean_silhouette_mask(side_mask_raw)

    y_top_f, y_heel_f, alpha_f, q_front = estimate_view_scale_and_quality(
        "front", front_bgr, front_landmarks, front_mask, height_cm
    )
    y_top_s, y_heel_s, alpha_s, q_side = estimate_view_scale_and_quality(
        "side", side_bgr, side_landmarks, side_mask, height_cm
    )

    fh, fw = front_bgr.shape[:2]
    sh_h, sh_w = side_bgr.shape[:2]
    lm_f = _lm_by_idx(front_landmarks)
    lm_s = _lm_by_idx(side_landmarks)

    y_sh_f, y_wa_f_nom, y_hp_f, x_sh_f, x_hp_f = _locate_anatomical_rows(
        lm_f, y_top_f, y_heel_f, fh, fw, "front"
    )
    y_sh_s, y_wa_s_nom, y_hp_s, x_sh_s, x_hp_s = _locate_anatomical_rows(
        lm_s, y_top_s, y_heel_s, sh_h, sh_w, "side"
    )

    # Search narrowest torso waist scanline within natural waist band [0.52..0.72] of torso height
    torso_h_f = max(y_hp_f - y_sh_f, 10)
    waist_band_start = int(np.clip(y_sh_f + 0.52 * torso_h_f, y_sh_f + 2, y_hp_f - 2))
    waist_band_end = int(np.clip(y_sh_f + 0.72 * torso_h_f, waist_band_start, y_hp_f - 1))

    best_waist_y_f = y_wa_f_nom
    best_waist_w = float("inf")
    step = max(1, (waist_band_end - waist_band_start) // 16)
    for y_try in range(waist_band_start, waist_band_end + 1, step):
        frac = (y_try - y_sh_f) / float(torso_h_f)
        xc_try = x_sh_f + frac * (x_hp_f - x_sh_f)
        lo_c, hi_c = _front_arm_clamp_bounds(lm_f, y_try, "waist", xc_try, y_sh_f, y_hp_f)
        _, _, w_try, _ = _measure_band_span(front_mask, y_try, xc_try, half_band=1, min_x_clamp=lo_c, max_x_clamp=hi_c)
        if 8.0 < w_try < best_waist_w:
            best_waist_w = w_try
            best_waist_y_f = y_try

    waist_frac = (best_waist_y_f - y_sh_f) / float(torso_h_f)
    best_waist_y_s = int(np.clip(round(y_sh_s + waist_frac * (y_hp_s - y_sh_s)), y_sh_s + 2, y_hp_s - 2))

    # Measure all three anatomical regions: shoulder, waist, hip
    region_rows = {
        "shoulder": (y_sh_f, y_sh_s, x_sh_f, x_sh_s),
        "waist": (
            best_waist_y_f,
            best_waist_y_s,
            x_sh_f + waist_frac * (x_hp_f - x_sh_f),
            x_sh_s + waist_frac * (x_hp_s - x_sh_s),
        ),
        "hip": (y_hp_f, y_hp_s, x_hp_f, x_hp_s),
    }

    measurements: Dict[str, ScanlineMeasurement] = {}
    for region, (yf, ys, xcf, xcs) in region_rows.items():
        lo_c, hi_c = _front_arm_clamp_bounds(lm_f, yf, region, xcf, y_sh_f, y_hp_f)
        f_xs, f_xe, f_w_px, arm_iso = _measure_band_span(
            front_mask, yf, xcf, half_band=2, min_x_clamp=lo_c, max_x_clamp=hi_c
        )
        s_xs, s_xe, s_d_px, _ = _measure_band_span(side_mask, ys, xcs, half_band=2)

        # Guard against degenerate zero-width scanline on bad images
        if f_w_px < 4.0:
            f_w_px = max(12.0, 0.14 * (y_heel_f - y_top_f))
            f_xs, f_xe = int(xcf - f_w_px / 2), int(xcf + f_w_px / 2)
            q_front.warnings.append(f"Weak silhouette at {region} scanline; fallback span applied.")
        if s_d_px < 4.0:
            s_d_px = max(10.0, 0.10 * (y_heel_s - y_top_s))
            s_xs, s_xe = int(xcs - s_d_px / 2), int(xcs + s_d_px / 2)
            q_side.warnings.append(f"Weak silhouette at {region} scanline; fallback depth applied.")

        front_width_cm = alpha_f * f_w_px
        side_depth_cm = alpha_s * s_d_px
        a_k = 0.5 * front_width_cm
        b_k = 0.5 * side_depth_cm
        circ_cm = ramanujan_ellipse_circumference(a_k, b_k)

        measurements[region] = ScanlineMeasurement(
            region=region,  # type: ignore[arg-type]
            front_y_px=int(yf),
            side_y_px=int(ys),
            front_x_start=int(f_xs),
            front_x_end=int(f_xe),
            side_x_start=int(s_xs),
            side_x_end=int(s_xe),
            front_width_px=round(f_w_px, 2),
            side_depth_px=round(s_d_px, 2),
            front_width_cm=round(front_width_cm, 2),
            side_depth_cm=round(side_depth_cm, 2),
            semi_axis_a_cm=round(a_k, 2),
            semi_axis_b_cm=round(b_k, 2),
            circumference_cm=round(circ_cm, 2),
            circumference_in=round(circ_cm / 2.54, 2),
            aspect_ratio_b_over_a=round(b_k / max(a_k, 1e-6), 3),
            arm_isolation_applied=arm_iso,
        )

    ann_f = ann_s = sil_f = sil_s = None
    if render_images:
        ann_f, sil_f = render_annotated_view(
            front_bgr, front_mask, front_landmarks, measurements,
            y_top_f, y_heel_f, alpha_f, height_cm, "front",
        )
        ann_s, sil_s = render_annotated_view(
            side_bgr, side_mask, side_landmarks, measurements,
            y_top_s, y_heel_s, alpha_s, height_cm, "side",
        )

    return (
        round(alpha_f, 5),
        round(alpha_s, 5),
        q_front,
        q_side,
        measurements,
        ann_f,
        ann_s,
        sil_f,
        sil_s,
    )
