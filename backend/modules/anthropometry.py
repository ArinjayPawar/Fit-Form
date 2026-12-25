"""Block 105: Dual-View Anthropometry Measurement Unit (Pure NumPy + Pillow).

Implements Sections 9.2 and 9.3 of FitForm with zero OpenCV/libGL native dependency:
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
import io
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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
    """Smooth mask edges via Pillow morphological close/open & remove isolated speckles."""
    binary = (mask > 127).astype(np.uint8) * 255
    if binary.sum() == 0:
        return binary

    pil_m = Image.fromarray(binary, mode="L")
    # Morphological close (Max -> Min) then open (Min -> Max)
    k = 3
    pil_m = pil_m.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
    pil_m = pil_m.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    cleaned = (np.asarray(pil_m, dtype=np.uint8) > 127).astype(np.uint8) * 255
    return cleaned


def _laplacian_variance(image_rgb: np.ndarray) -> float:
    """Fast pure-NumPy 3x3 discrete Laplacian variance for image sharpness."""
    gray = (
        0.299 * image_rgb[:, :, 0].astype(np.float64)
        + 0.587 * image_rgb[:, :, 1].astype(np.float64)
        + 0.114 * image_rgb[:, :, 2].astype(np.float64)
    )
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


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
    runs = _find_contiguous_runs(row_binary)
    if not runs:
        return int(center_x), int(center_x), False

    arm_isolated = len(runs) > 1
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


def _synthesize_pose_guided_mask(
    image_rgb: np.ndarray,
    landmarks: List[LandmarkPoint],
    view: str,
) -> np.ndarray:
    """Pure NumPy/Pillow pose-guided background-difference silhouette fallback.

    Used automatically whenever a browser or MediaPipe segmentation mask is
    sparse/empty or bleeds across the background. Combines outer-strip background
    color distance inside an anatomical skeleton corridor with a conservative
    inner body core so scanline extraction never hard-fails on valid poses.
    """
    h, w = image_rgb.shape[:2]
    lm_map = _lm_by_idx(landmarks)

    ys_vis = [lm.py for lm in landmarks if lm.visibility >= 0.15 and 0 <= lm.py <= h]
    if len(ys_vis) >= 2:
        y_min = max(0.0, min(ys_vis))
        y_max = min(float(h - 1), max(ys_vis))
        span = max(y_max - y_min, 0.25 * h)
    else:
        y_min, y_max, span = 0.08 * h, 0.92 * h, 0.84 * h

    sh = _avg_visible_point(lm_map, [LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER], min_vis=0.15)
    hp = _avg_visible_point(lm_map, [LM_LEFT_HIP, LM_RIGHT_HIP], min_vis=0.15)
    head = _avg_visible_point(lm_map, [LM_NOSE, LM_LEFT_EYE, LM_RIGHT_EYE, LM_LEFT_EAR, LM_RIGHT_EAR], min_vis=0.15)

    cx_sh = sh[0] if sh else w * 0.5
    y_sh = sh[1] if sh else y_min + 0.185 * span
    cx_hp = hp[0] if hp else cx_sh
    y_hp = hp[1] if hp else y_min + 0.515 * span
    torso_h = max(y_hp - y_sh, 0.18 * span)

    if view == "front" and LM_LEFT_SHOULDER in lm_map and LM_RIGHT_SHOULDER in lm_map:
        sh_half = max(abs(lm_map[LM_LEFT_SHOULDER].px - lm_map[LM_RIGHT_SHOULDER].px) * 0.68, 0.10 * span)
    else:
        sh_half = 0.11 * span if view == "side" else 0.13 * span

    if view == "front" and LM_LEFT_HIP in lm_map and LM_RIGHT_HIP in lm_map:
        hp_half = max(abs(lm_map[LM_LEFT_HIP].px - lm_map[LM_RIGHT_HIP].px) * 0.72, 0.08 * span)
    else:
        hp_half = 0.095 * span if view == "side" else 0.11 * span

    # Build expanded anatomical search corridor & conservative inner body core
    corridor_pil = Image.new("L", (w, h), 0)
    core_pil = Image.new("L", (w, h), 0)
    cd = ImageDraw.Draw(corridor_pil)
    kd = ImageDraw.Draw(core_pil)

    head_rx = max(8.0, (0.055 if view == "front" else 0.065) * span)
    head_ry = max(10.0, 0.072 * span)
    hx = head[0] if head else cx_sh
    hy = head[1] if head else max(head_ry, y_sh - 0.10 * span)

    cd.ellipse([(hx - head_rx * 1.45, hy - head_ry * 1.35), (hx + head_rx * 1.45, hy + head_ry * 1.2)], fill=255)
    kd.ellipse([(hx - head_rx * 0.85, hy - head_ry * 0.85), (hx + head_rx * 0.85, hy + head_ry * 0.85)], fill=255)

    # Neck
    neck_r = max(5.0, 0.036 * span)
    cd.line([(hx, hy + head_ry * 0.6), (cx_sh, y_sh)], fill=255, width=int(neck_r * 3.0))
    kd.line([(hx, hy + head_ry * 0.6), (cx_sh, y_sh)], fill=255, width=int(neck_r * 1.8))

    # Torso polygon (expanded corridor vs realistic inner core)
    for drawer, mult in ((cd, 1.55), (kd, 0.82)):
        sw_m = sh_half * mult
        hw_m = hp_half * mult
        ww_m = min(sw_m, hw_m) * (0.94 if mult > 1.0 else 0.86)
        y_wa = y_sh + 0.62 * torso_h
        cx_wa = cx_sh + 0.62 * (cx_hp - cx_sh)
        poly = [
            (cx_sh - sw_m, y_sh - 0.02 * span),
            (cx_sh + sw_m, y_sh - 0.02 * span),
            (cx_wa + ww_m, y_wa),
            (cx_hp + hw_m, y_hp + 0.03 * span),
            (cx_hp - hw_m, y_hp + 0.03 * span),
            (cx_wa - ww_m, y_wa),
        ]
        drawer.polygon(poly, fill=255)

    # Limbs along detected skeleton edges
    limb_edges = [
        (11, 13, 0.038), (13, 15, 0.032),
        (12, 14, 0.038), (14, 16, 0.032),
        (23, 25, 0.062), (25, 27, 0.045), (27, 29, 0.038), (27, 31, 0.038),
        (24, 26, 0.062), (26, 28, 0.045), (28, 30, 0.038), (28, 32, 0.038),
    ]
    for a, b, width_frac in limb_edges:
        if a in lm_map and b in lm_map and lm_map[a].visibility >= 0.15 and lm_map[b].visibility >= 0.15:
            p1 = (lm_map[a].px, lm_map[a].py)
            p2 = (lm_map[b].px, lm_map[b].py)
            cd.line([p1, p2], fill=255, width=max(8, int(width_frac * span * 2.2)))
            kd.line([p1, p2], fill=255, width=max(5, int(width_frac * span * 1.1)))

    corridor = np.asarray(corridor_pil, dtype=np.uint8) > 127
    core = np.asarray(core_pil, dtype=np.uint8) > 127

    # Row-band local background color estimation (handles wall vs floor lighting gradients)
    bx = max(4, int(w * 0.10))
    img_f = image_rgb.astype(np.float32)
    left_strip = img_f[:, :bx, :]
    right_strip = img_f[:, w - bx :, :]
    left_out = ~corridor[:, :bx]
    right_out = ~corridor[:, w - bx :]

    n_bands = 16
    band_edges = np.linspace(0, h, n_bands + 1, dtype=int)
    bg_rows = np.zeros((h, 3), dtype=np.float32)
    thresh_rows = np.full(h, 28.0, dtype=np.float32)

    # Global fallback border median
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:, :bx] = True
    border_mask[:, w - bx :] = True
    border_mask[: max(4, int(h * 0.05)), :] = True
    global_bg = img_f[border_mask & (~corridor)]
    if global_bg.shape[0] < 32:
        global_bg = img_f[border_mask]
    g_med = np.median(global_bg, axis=0) if global_bg.shape[0] >= 8 else np.array([128.0, 128.0, 128.0], dtype=np.float32)
    g_mad = float(np.median(np.linalg.norm(global_bg - g_med, axis=1))) if global_bg.shape[0] >= 8 else 12.0

    for bi in range(n_bands):
        r0, r1 = int(band_edges[bi]), int(band_edges[bi + 1])
        if r1 <= r0:
            continue
        ls = left_strip[r0:r1][left_out[r0:r1]]
        rs = right_strip[r0:r1][right_out[r0:r1]]
        samples = np.concatenate([ls, rs], axis=0) if (ls.size and rs.size) else (ls if ls.size else rs)
        if samples.shape[0] >= 20:
            b_med = np.median(samples, axis=0)
            b_mad = float(np.median(np.linalg.norm(samples - b_med, axis=1)))
            bg_rows[r0:r1] = b_med
            thresh_rows[r0:r1] = max(20.0, min(58.0, 2.5 * b_mad + 16.0))
        else:
            bg_rows[r0:r1] = g_med
            thresh_rows[r0:r1] = max(20.0, min(58.0, 2.5 * g_mad + 16.0))

    dist_map = np.linalg.norm(img_f - bg_rows[:, None, :], axis=2)
    seg = (corridor & (dist_map >= thresh_rows[:, None])) | core

    mask_u8 = clean_silhouette_mask(seg.astype(np.uint8) * 255)
    cov = float(np.count_nonzero(mask_u8)) / float(max(h * w, 1))
    if cov < 0.02 or cov > 0.85:
        mask_u8 = clean_silhouette_mask(core.astype(np.uint8) * 255)
    return mask_u8


def estimate_view_scale_and_quality(
    view: str,
    image_rgb: np.ndarray,
    landmarks: List[LandmarkPoint],
    mask: np.ndarray,
    height_cm: float,
) -> Tuple[float, float, float, ImageQualityReport]:
    """Compute y_top, y_heel, alpha (cm/px), and vision quality metrics for one view."""
    h, w = image_rgb.shape[:2]
    lm_map = _lm_by_idx(landmarks)
    warnings: List[str] = []

    lap_var = _laplacian_variance(image_rgb)
    blur_score = min(1.0, lap_var / 140.0)
    if blur_score < 0.35:
        warnings.append("Image appears soft or motion-blurred.")

    mean_luma = float(np.mean(image_rgb)) / 255.0
    if 0.22 <= mean_luma <= 0.82:
        brightness_score = 1.0
    elif mean_luma < 0.22:
        brightness_score = max(0.15, mean_luma / 0.22)
        warnings.append("Image is underexposed / dark; increase ambient lighting.")
    else:
        brightness_score = max(0.15, (1.0 - mean_luma) / 0.18)
        warnings.append("Image is overexposed / washed out.")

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

    key_indices = [
        LM_NOSE,
        LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER,
        LM_LEFT_HIP, LM_RIGHT_HIP,
        LM_LEFT_KNEE, LM_RIGHT_KNEE,
        LM_LEFT_ANKLE, LM_RIGHT_ANKLE,
        LM_LEFT_HEEL, LM_RIGHT_HEEL,
    ]
    if view == "side":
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

    fg_ys = np.where(mask.any(axis=1))[0]
    if fg_ys.size < 20:
        raise ValueError(f"Could not extract full-body silhouette in {view} image.")

    mask_top_y = float(fg_ys[0])
    mask_bottom_y = float(fg_ys[-1])

    head_pt = _avg_visible_point(lm_map, [LM_NOSE, LM_LEFT_EYE, LM_RIGHT_EYE, LM_LEFT_EAR, LM_RIGHT_EAR])
    y_top_px = mask_top_y
    if head_pt is not None:
        hx, hy, _ = head_pt
        band_half = max(12, int(w * 0.14))
        x_lo = max(0, int(hx) - band_half)
        x_hi = min(w, int(hx) + band_half)
        head_ys = np.where(mask[:, x_lo:x_hi].any(axis=1))[0]
        if head_ys.size > 0 and head_ys[0] <= hy:
            y_top_px = float(head_ys[0])

    heel_pts = [lm_map[i] for i in (LM_LEFT_HEEL, LM_RIGHT_HEEL) if i in lm_map and lm_map[i].visibility >= 0.25]
    ankle_pts = [lm_map[i] for i in (LM_LEFT_ANKLE, LM_RIGHT_ANKLE) if i in lm_map and lm_map[i].visibility >= 0.25]
    if heel_pts:
        lm_heel_y = float(max(p.py for p in heel_pts))
        if 0 <= lm_heel_y < h and abs(mask_bottom_y - lm_heel_y) <= 0.09 * h:
            y_heel_px = 0.55 * lm_heel_y + 0.45 * mask_bottom_y
        elif y_top_px + 40 < lm_heel_y < h:
            y_heel_px = lm_heel_y
        else:
            y_heel_px = mask_bottom_y
    elif ankle_pts:
        lm_ankle_y = float(max(p.py for p in ankle_pts))
        est_heel_y = min(float(h - 1), lm_ankle_y + 0.045 * max(lm_ankle_y - y_top_px, 40.0))
        y_heel_px = 0.5 * est_heel_y + 0.5 * mask_bottom_y if abs(mask_bottom_y - est_heel_y) <= 0.10 * h else mask_bottom_y
        warnings.append("Heel landmarks partially occluded; estimated heel line from ankles & silhouette base.")
    else:
        warnings.append("Heel landmarks partially occluded; using silhouette base for height scale.")
        y_heel_px = mask_bottom_y

    span_px = max(y_heel_px - y_top_px, 1.0)
    if span_px < max(40.0, 0.25 * h):
        warnings.append("Detected vertical body span is unusually short; verify full head-to-heel framing.")

    alpha_cm_per_px = height_cm / span_px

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
) -> Tuple[int, int, int, float, float]:
    span = max(y_heel - y_top, 1.0)
    sh = _avg_visible_point(lm_map, [LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER], min_vis=0.25)
    hp = _avg_visible_point(lm_map, [LM_LEFT_HIP, LM_RIGHT_HIP], min_vis=0.25)

    if sh is not None and hp is not None and (hp[1] - sh[1]) > 0.12 * span:
        x_sh, y_sh = sh[0], sh[1]
        x_hp, y_hp = hp[0], hp[1]
    else:
        x_sh = img_w * 0.5
        x_hp = img_w * 0.5
        y_sh = y_top + 0.185 * span
        y_hp = y_top + 0.515 * span

    y_sh_i = int(np.clip(round(y_sh), 2, img_h - 3))
    y_hp_i = int(np.clip(round(y_hp), y_sh_i + 6, img_h - 3))
    y_waist_i = int(np.clip(round(y_sh + 0.62 * (y_hp - y_sh)), y_sh_i + 3, y_hp_i - 2))
    return y_sh_i, y_waist_i, y_hp_i, x_sh, x_hp


def _interp_arm_center_x(
    lm_map: Dict[int, LandmarkPoint],
    sh_i: int,
    el_i: int,
    wr_i: int,
    y_row: float,
) -> Optional[float]:
    """Interpolate arm centerline X along Shoulder -> Elbow -> Wrist at scanline y_row."""
    if sh_i not in lm_map or el_i not in lm_map:
        return None
    sh = lm_map[sh_i]
    el = lm_map[el_i]
    if min(sh.visibility, el.visibility) < 0.25:
        return None
    if sh.py <= y_row <= el.py and abs(el.py - sh.py) > 2.0:
        t = (y_row - sh.py) / (el.py - sh.py)
        return sh.px + t * (el.px - sh.px)
    if wr_i in lm_map:
        wr = lm_map[wr_i]
        if wr.visibility >= 0.25 and el.py <= y_row <= wr.py + 16.0 and abs(wr.py - el.py) > 2.0:
            t = min(1.05, (y_row - el.py) / (wr.py - el.py))
            return el.px + t * (wr.px - el.px)
    return None


def _front_arm_clamp_bounds(
    lm_map: Dict[int, LandmarkPoint],
    y_row: int,
    region: str,
    x_center: float,
    y_sh: int,
    y_hp: int,
    mask_row_runs: int = 1,
) -> Tuple[Optional[float], Optional[float]]:
    if LM_LEFT_SHOULDER not in lm_map or LM_RIGHT_SHOULDER not in lm_map:
        return None, None

    sh_xs = sorted([lm_map[LM_LEFT_SHOULDER].px, lm_map[LM_RIGHT_SHOULDER].px])
    sh_span = max(sh_xs[1] - sh_xs[0], 10.0)

    if region == "shoulder":
        half_max = 0.72 * sh_span
        return x_center - half_max, x_center + half_max

    if LM_LEFT_HIP in lm_map and LM_RIGHT_HIP in lm_map:
        hp_xs = sorted([lm_map[LM_LEFT_HIP].px, lm_map[LM_RIGHT_HIP].px])
        hp_span = max(hp_xs[1] - hp_xs[0], 10.0)
    else:
        hp_span = 0.74 * sh_span

    # Interpolate exact left/right arm centerlines at y_row
    arm_candidates = [
        _interp_arm_center_x(lm_map, LM_LEFT_SHOULDER, LM_LEFT_ELBOW, LM_LEFT_WRIST, float(y_row)),
        _interp_arm_center_x(lm_map, LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW, LM_RIGHT_WRIST, float(y_row)),
    ]
    arm_left = [ax for ax in arm_candidates if ax is not None and ax < x_center]
    arm_right = [ax for ax in arm_candidates if ax is not None and ax > x_center]

    # When arms are pressed against the torso (single merged contour run), slice inward
    # past the anatomical arm radius (~0.175*sh_span at waist, ~0.155*sh_span at hip).
    # When arms are already separated in A-pose (runs >= 2), keep gentle fallback margin.
    merged_arms = mask_row_runs <= 1

    if region == "waist":
        max_half = max(0.54 * sh_span, 0.90 * hp_span)
        min_half = 0.52 * hp_span
        lo = x_center - max_half
        hi = x_center + max_half
        arm_radius = (0.175 if merged_arms else 0.08) * sh_span
        if arm_left:
            arm_x = max(arm_left)
            if arm_x < x_center - 0.25 * sh_span:
                lo = max(lo, min(x_center - min_half, arm_x + arm_radius))
        if arm_right:
            arm_x = min(arm_right)
            if arm_x > x_center + 0.25 * sh_span:
                hi = min(hi, max(x_center + min_half, arm_x - arm_radius))
        return lo, hi

    if region == "hip":
        max_half = max(0.62 * sh_span, 1.04 * hp_span)
        min_half = 0.58 * hp_span
        lo = x_center - max_half
        hi = x_center + max_half
        arm_radius = (0.155 if merged_arms else 0.06) * sh_span
        if arm_left:
            arm_x = max(arm_left)
            if arm_x < x_center - 0.30 * sh_span:
                lo = max(lo, min(x_center - min_half, arm_x + arm_radius))
        if arm_right:
            arm_x = min(arm_right)
            if arm_x > x_center + 0.30 * sh_span:
                hi = min(hi, max(x_center + min_half, arm_x - arm_radius))
        return lo, hi

    return None, None


def _encode_pil_png_b64(img: Image.Image, max_dim: int = 860) -> str:
    w, h = img.size
    if max(w, h) > max_dim:
        sc = max_dim / float(max(w, h))
        img = img.resize((int(w * sc), int(h * sc)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_annotated_view(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    landmarks: List[LandmarkPoint],
    measurements: Dict[str, ScanlineMeasurement],
    y_top: float,
    y_heel: float,
    alpha_cm_per_px: float,
    height_cm: float,
    view: str,
) -> Tuple[str, str]:
    """Render annotated measurement overlay & silhouette preview as base64 PNGs via Pillow."""
    h, w = image_rgb.shape[:2]
    # Translucent tint on foreground silhouette
    tint_rgb = np.array([0, 240, 255] if view == "front" else [212, 255, 0], dtype=np.float32)
    blended = image_rgb.astype(np.float32)
    fg = mask > 127
    blended[fg] = 0.84 * blended[fg] + 0.16 * tint_rgb
    vis = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(vis)

    # Skeleton lines & nodes
    lm_map = _lm_by_idx(landmarks)
    for a, b in SKELETON_EDGES:
        if a in lm_map and b in lm_map and lm_map[a].visibility > 0.3 and lm_map[b].visibility > 0.3:
            draw.line([(lm_map[a].px, lm_map[a].py), (lm_map[b].px, lm_map[b].py)], fill=(200, 210, 225), width=2)
    for lm in landmarks:
        if lm.visibility > 0.35:
            r = 3
            draw.ellipse([(lm.px - r, lm.py - r), (lm.px + r, lm.py + r)], fill=(255, 255, 255))

    # Height calibration bracket
    bx = max(18, int(w * 0.06))
    yt_i = int(np.clip(y_top, 0, h - 1))
    yh_i = int(np.clip(y_heel, 0, h - 1))
    draw.line([(bx, yt_i), (bx, yh_i)], fill=(245, 245, 255), width=2)
    draw.line([(bx - 8, yt_i), (bx + 16, yt_i)], fill=(245, 245, 255), width=2)
    draw.line([(bx - 8, yh_i), (bx + 16, yh_i)], fill=(245, 245, 255), width=2)

    colors = {
        "shoulder": (0, 240, 255),
        "waist": (212, 255, 0),
        "hip": (255, 46, 85),
    }

    for region in ("shoulder", "waist", "hip"):
        m = measurements[region]
        col = colors[region]
        if view == "front":
            y_px, xs, xe, val_cm = m.front_y_px, m.front_x_start, m.front_x_end, m.front_width_cm
            tag = f"{region.upper()} W: {val_cm:.1f} cm"
        else:
            y_px, xs, xe, val_cm = m.side_y_px, m.side_x_start, m.side_x_end, m.side_depth_cm
            tag = f"{region.upper()} D: {val_cm:.1f} cm"

        for gx in range(0, w, 14):
            draw.line([(gx, y_px), (min(w - 1, gx + 6), y_px)], fill=col, width=1)
        draw.line([(xs, y_px), (xe, y_px)], fill=col, width=4)
        for ex in (xs, xe):
            draw.ellipse([(ex - 5, y_px - 5), (ex + 5, y_px + 5)], fill=col)

        tx = int(np.clip(xs, 12, max(12, w - 150)))
        ty = max(36, y_px - 22)
        draw.rectangle([(tx - 4, ty - 2), (tx + len(tag) * 7 + 8, ty + 15)], fill=(10, 12, 18), outline=col)
        draw.text((tx + 2, ty + 1), tag, fill=col)

    draw.rectangle([(0, 0), (w, 28)], fill=(8, 10, 16))
    draw.text((10, 8), f"{view.upper()} VIEW | H={height_cm:.1f}cm | alpha={alpha_cm_per_px:.4f} cm/px", fill=(240, 244, 250))

    # Silhouette mask preview
    sil_arr = np.full((h, w, 3), (12, 14, 20), dtype=np.uint8)
    sil_arr[fg] = (232, 245, 255) if view == "front" else (238, 255, 205)
    sil_img = Image.fromarray(sil_arr, mode="RGB")
    sdraw = ImageDraw.Draw(sil_img)
    for region in ("shoulder", "waist", "hip"):
        m = measurements[region]
        col = colors[region]
        y_px = m.front_y_px if view == "front" else m.side_y_px
        xs = m.front_x_start if view == "front" else m.side_x_start
        xe = m.front_x_end if view == "front" else m.side_x_end
        sdraw.line([(xs, y_px), (xe, y_px)], fill=col, width=4)

    return _encode_pil_png_b64(vis), _encode_pil_png_b64(sil_img)


def compute_dual_view_anthropometry(
    front_bgr: np.ndarray,
    side_bgr: np.ndarray,
    front_landmarks: List[LandmarkPoint],
    side_landmarks: List[LandmarkPoint],
    front_mask_raw: np.ndarray,
    side_mask_raw: np.ndarray,
    height_cm: float,
    render_images: bool = True,
    weight_kg: Optional[float] = None,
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
    """Execute full Block 105 dual-view elliptical anthropometry pipeline.

    Note: front_bgr / side_bgr parameter names are kept for API compatibility; arrays
    are treated cleanly as RGB uint8 (HxWx3).
    """
    if height_cm < 80.0 or height_cm > 260.0:
        raise ValueError("Height must be between 80 cm and 260 cm.")

    front_mask = clean_silhouette_mask(front_mask_raw)
    side_mask = clean_silhouette_mask(side_mask_raw)

    front_mask_repaired = False
    side_mask_repaired = False
    f_cov = float(np.count_nonzero(front_mask)) / float(max(front_mask.size, 1))
    s_cov = float(np.count_nonzero(side_mask)) / float(max(side_mask.size, 1))
    if np.where(front_mask.any(axis=1))[0].size < 20 or f_cov < 0.015 or f_cov > 0.86:
        front_mask = _synthesize_pose_guided_mask(front_bgr, front_landmarks, "front")
        front_mask_repaired = True
    if np.where(side_mask.any(axis=1))[0].size < 20 or s_cov < 0.015 or s_cov > 0.86:
        side_mask = _synthesize_pose_guided_mask(side_bgr, side_landmarks, "side")
        side_mask_repaired = True

    y_top_f, y_heel_f, alpha_f, q_front = estimate_view_scale_and_quality(
        "front", front_bgr, front_landmarks, front_mask, height_cm
    )
    y_top_s, y_heel_s, alpha_s, q_side = estimate_view_scale_and_quality(
        "side", side_bgr, side_landmarks, side_mask, height_cm
    )
    if front_mask_repaired:
        q_front.warnings.append("Silhouette extracted via pose-guided segmentation fallback.")
        q_front.quality_score = round(max(0.05, q_front.quality_score - 0.04), 3)
    if side_mask_repaired:
        q_side.warnings.append("Silhouette extracted via pose-guided segmentation fallback.")
        q_side.quality_score = round(max(0.05, q_side.quality_score - 0.04), 3)

    fh, fw = front_bgr.shape[:2]
    sh_h, sh_w = side_bgr.shape[:2]
    lm_f = _lm_by_idx(front_landmarks)
    lm_s = _lm_by_idx(side_landmarks)

    y_sh_f, y_wa_f_nom, y_hp_f, x_sh_f, x_hp_f = _locate_anatomical_rows(
        lm_f, y_top_f, y_heel_f, fh, fw
    )
    y_sh_s, y_wa_s_nom, y_hp_s, x_sh_s, x_hp_s = _locate_anatomical_rows(
        lm_s, y_top_s, y_heel_s, sh_h, sh_w
    )

    torso_h_f = max(y_hp_f - y_sh_f, 10)
    waist_band_start = int(np.clip(y_sh_f + 0.56 * torso_h_f, y_sh_f + 2, y_hp_f - 2))
    waist_band_end = int(np.clip(y_sh_f + 0.75 * torso_h_f, waist_band_start, y_hp_f - 1))

    best_waist_y_f = y_wa_f_nom
    best_waist_w = float("inf")
    step = max(1, (waist_band_end - waist_band_start) // 16)
    for y_try in range(waist_band_start, waist_band_end + 1, step):
        frac = (y_try - y_sh_f) / float(torso_h_f)
        xc_try = x_sh_f + frac * (x_hp_f - x_sh_f)
        n_runs = len(_find_contiguous_runs(front_mask[y_try]))
        lo_c, hi_c = _front_arm_clamp_bounds(lm_f, y_try, "waist", xc_try, y_sh_f, y_hp_f, mask_row_runs=n_runs)
        _, _, w_try, _ = _measure_band_span(front_mask, y_try, xc_try, half_band=1, min_x_clamp=lo_c, max_x_clamp=hi_c)
        if 8.0 < w_try < best_waist_w:
            best_waist_w = w_try
            best_waist_y_f = y_try

    waist_frac = (best_waist_y_f - y_sh_f) / float(torso_h_f)
    best_waist_y_s = int(np.clip(round(y_sh_s + waist_frac * (y_hp_s - y_sh_s)), y_sh_s + 2, y_hp_s - 2))

    # Estimate oblique side-view angle cos(phi) from side vs front shoulder/hip joint separation
    cos_sh = 0.0
    cos_hp = 0.0
    if (
        LM_LEFT_SHOULDER in lm_f and LM_RIGHT_SHOULDER in lm_f
        and LM_LEFT_SHOULDER in lm_s and LM_RIGHT_SHOULDER in lm_s
    ):
        sh_f_cm = abs(lm_f[LM_LEFT_SHOULDER].px - lm_f[LM_RIGHT_SHOULDER].px) * alpha_f
        sh_s_cm = abs(lm_s[LM_LEFT_SHOULDER].px - lm_s[LM_RIGHT_SHOULDER].px) * alpha_s
        if sh_f_cm > 10.0:
            cos_sh = min(0.45, max(0.0, sh_s_cm / sh_f_cm))
    if (
        LM_LEFT_HIP in lm_f and LM_RIGHT_HIP in lm_f
        and LM_LEFT_HIP in lm_s and LM_RIGHT_HIP in lm_s
    ):
        hp_f_cm = abs(lm_f[LM_LEFT_HIP].px - lm_f[LM_RIGHT_HIP].px) * alpha_f
        hp_s_cm = abs(lm_s[LM_LEFT_HIP].px - lm_s[LM_RIGHT_HIP].px) * alpha_s
        if hp_f_cm > 6.0:
            cos_hp = min(0.45, max(0.0, hp_s_cm / hp_f_cm))

    if max(cos_sh, cos_hp) > 0.34:
        q_side.warnings.append(
            "Side profile appears slightly angled (<70°); turn strictly 90° sideways for sharpest depth precision."
        )

    bmi_est = (weight_kg / ((height_cm / 100.0) ** 2)) if (weight_kg and weight_kg > 20.0) else 24.0
    # Anatomical upper bound on sagittal depth / coronal width (ANSUR-II cross-section envelope)
    max_waist_ba = min(0.86, max(0.74, 0.74 + 0.014 * max(0.0, bmi_est - 25.0)))
    max_hip_ba = min(0.84, max(0.73, 0.73 + 0.012 * max(0.0, bmi_est - 25.0)))

    region_rows = {
        "shoulder": (y_sh_f, y_sh_s, x_sh_f, x_sh_s, cos_sh, None),
        "waist": (
            best_waist_y_f,
            best_waist_y_s,
            x_sh_f + waist_frac * (x_hp_f - x_sh_f),
            x_sh_s + waist_frac * (x_hp_s - x_sh_s),
            0.5 * (cos_sh + cos_hp),
            max_waist_ba,
        ),
        "hip": (y_hp_f, y_hp_s, x_hp_f, x_hp_s, cos_hp, max_hip_ba),
    }

    measurements: Dict[str, ScanlineMeasurement] = {}
    drape_flagged = False
    for region, (yf, ys, xcf, xcs, cos_phi, max_ba) in region_rows.items():
        n_runs_f = len(_find_contiguous_runs(front_mask[yf]))
        lo_c, hi_c = _front_arm_clamp_bounds(lm_f, yf, region, xcf, y_sh_f, y_hp_f, mask_row_runs=n_runs_f)
        f_xs, f_xe, f_w_px, arm_iso = _measure_band_span(
            front_mask, yf, xcf, half_band=2, min_x_clamp=lo_c, max_x_clamp=hi_c
        )

        # In side view, use trimmed 25th-percentile span over a tight local band at waist/hip
        # so untucked shirt hem flares do not artificially spike torso depth.
        if region in ("waist", "hip"):
            y_lo = max(0, ys - (4 if region == "waist" else 2))
            y_hi = min(sh_h - 1, ys + (6 if region == "waist" else 10))
            band_samples = []
            for yb in range(y_lo, y_hi + 1):
                bxs, bxe, _ = _pick_torso_run(side_mask[yb], xcs)
                bw = float(bxe - bxs)
                if bw > 4.0:
                    band_samples.append((bw, bxs, bxe))
            if band_samples:
                band_samples.sort(key=lambda t: t[0])
                pick = band_samples[int(len(band_samples) * 0.25)]
                s_d_px, s_xs, s_xe = pick[0], pick[1], pick[2]
            else:
                s_xs, s_xe, s_d_px, _ = _measure_band_span(side_mask, ys, xcs, half_band=2)
        else:
            s_xs, s_xe, s_d_px, _ = _measure_band_span(side_mask, ys, xcs, half_band=2)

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

        # Exact oblique ellipse de-projection when side pose is slightly angled (cos_phi > 0.14)
        if cos_phi > 0.14 and side_depth_cm < front_width_cm:
            sin2 = max(0.65, 1.0 - cos_phi * cos_phi)
            disc = side_depth_cm * side_depth_cm - (front_width_cm * cos_phi) ** 2
            if disc > (0.60 * side_depth_cm) ** 2:
                side_depth_cm = math.sqrt(disc / sin2)

        # Loose clothing / shirt-drape guard on sagittal depth
        if max_ba is not None and side_depth_cm > max_ba * front_width_cm:
            side_depth_cm = max_ba * front_width_cm
            s_d_px = side_depth_cm / max(alpha_s, 1e-6)
            mid_s = 0.5 * (s_xs + s_xe)
            s_xs = int(round(mid_s - 0.5 * s_d_px))
            s_xe = int(round(mid_s + 0.5 * s_d_px))
            drape_flagged = True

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

    if drape_flagged:
        q_side.warnings.append(
            "Loose shirt drape or shadow bleed detected in side profile; depth stabilized — wear fitted/tucked attire for peak accuracy."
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
