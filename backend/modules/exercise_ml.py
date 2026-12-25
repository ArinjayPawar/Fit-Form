"""Pure-NumPy Invariant Biomechanical Feature Extractor & Trained MLP Exercise Classifiers.

Trained offline on 95,000+ real labeled MediaPipe exercise frames across all 5 exercises:
  - squat_stage  : down / up (Squat depth & repetition phase)
  - pushup_stage : down / up (Push-up depth & repetition phase)
  - plank_form   : C (Correct) / L (Low back / hip sag) / H (High back / hip pike)
  - bicep_form   : C (Correct upright curl) / L (Lean-back / torso swing cheat)
  - lunge_stage  : I (Standing) / M (Mid) / D (Full lunge depth)
  - lunge_err    : C (Correct knee tracking) / L (Knee-over-toe error)

All features are hip-centered, torso-length normalized, and trained with L<->R horizontal
mirror augmentation so inference is scale-, translation-, resolution-, and facing-invariant.
Runs in pure NumPy (<0.1 ms/frame) with zero scikit-learn/PyTorch runtime dependency.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.schemas import LandmarkPoint

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
WEIGHTS_PATH = MODELS_DIR / "exercise_ml_weights.npz"
METRICS_PATH = MODELS_DIR / "exercise_ml_metrics.json"

# Canonical MediaPipe landmark indices for each trained task
SQUAT_LMS = [0, 11, 12, 23, 24, 25, 26, 27, 28]
PUSHUP_LMS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
PLANK_LMS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
BICEP_LMS = [0, 11, 12, 13, 14, 15, 16, 23, 24]
LUNGE_LMS = [0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

LR_SWAP_PAIRS = [
    (11, 12), (13, 14), (15, 16),
    (23, 24), (25, 26), (27, 28),
    (29, 30), (31, 32),
]


def _ang2(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    nb = math.hypot(bax, bay)
    nc = math.hypot(bcx, bcy)
    if nb < 1e-8 or nc < 1e-8:
        return 180.0
    cosv = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / (nb * nc)))
    return math.degrees(math.acos(cosv))


def _vert_tilt(p_top: Tuple[float, float], p_bot: Tuple[float, float]) -> float:
    dx = abs(p_top[0] - p_bot[0])
    dy = abs(p_bot[1] - p_top[1])
    return math.degrees(math.atan2(dx, max(dy, 1e-8)))


def _horiz_tilt(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    dx = abs(p2[0] - p1[0])
    dy = abs(p2[1] - p1[1])
    return math.degrees(math.atan2(dy, max(dx, 1e-8)))


def _signed_hip_off(sh: Tuple[float, float], hp: Tuple[float, float], ak: Tuple[float, float]) -> float:
    dx = ak[0] - sh[0]
    dy = ak[1] - sh[1]
    seg = math.hypot(dx, dy)
    if seg < 1e-6:
        return 0.0
    if abs(dx) > 1e-6:
        t = (hp[0] - sh[0]) / dx
        y_line = sh[1] + t * dy
        return (hp[1] - y_line) / seg
    return 0.0


def mirror_coords_dict(coords: Dict[int, Tuple[float, float]]) -> Dict[int, Tuple[float, float]]:
    """Mirror pose horizontally (x -> -x) and swap left/right anatomical indices."""
    flipped = {idx: (-x, y) for idx, (x, y) in coords.items()}
    out = dict(flipped)
    for l_idx, r_idx in LR_SWAP_PAIRS:
        if l_idx in flipped and r_idx in flipped:
            out[l_idx], out[r_idx] = flipped[r_idx], flipped[l_idx]
    return out


def _normalize_frame(
    coords: Dict[int, Tuple[float, float]], indices: List[int]
) -> Tuple[Dict[int, Tuple[float, float]], float]:
    """Hip-center and torso-length normalize 2D coordinates into canonical body units."""
    # Fallback cleanly if one side missing
    lh = coords.get(23, coords.get(24, (0.0, 0.0)))
    rh = coords.get(24, coords.get(23, (0.0, 0.0)))
    ls = coords.get(11, coords.get(12, (0.0, -1.0)))
    rs = coords.get(12, coords.get(11, (0.0, -1.0)))

    hx, hy = 0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1])
    sx, sy = 0.5 * (ls[0] + rs[0]), 0.5 * (ls[1] + rs[1])
    torso_len = max(math.hypot(sx - hx, sy - hy), 1e-4)

    normed: Dict[int, Tuple[float, float]] = {}
    for idx in indices:
        x, y = coords.get(idx, (hx, hy))
        normed[idx] = ((x - hx) / torso_len, (y - hy) / torso_len)
    return normed, torso_len


def extract_features(task: str, coords: Dict[int, Tuple[float, float]]) -> np.ndarray:
    """Compute invariant biomechanical feature vector for a given ML task."""
    if task == "squat_stage":
        n, _ = _normalize_frame(coords, SQUAT_LMS)
        feats: List[float] = []
        for idx in SQUAT_LMS:
            feats.extend(n[idx])
        lk = _ang2(n[23], n[25], n[27]) / 180.0
        rk = _ang2(n[24], n[26], n[28]) / 180.0
        lh_a = _ang2(n[11], n[23], n[25]) / 180.0
        rh_a = _ang2(n[12], n[24], n[26]) / 180.0
        sh_m = (0.5 * (n[11][0] + n[12][0]), 0.5 * (n[11][1] + n[12][1]))
        kn_y = 0.5 * (n[25][1] + n[26][1])
        ak_y = 0.5 * (n[27][1] + n[28][1])
        knee_w = abs(n[25][0] - n[26][0])
        ank_w = max(abs(n[27][0] - n[28][0]), 0.08)
        feats.extend([
            lk, rk, min(lk, rk), max(lk, rk),
            lh_a, rh_a,
            _vert_tilt(sh_m, (0.0, 0.0)) / 90.0,
            -kn_y,          # hip_y (0) - knee_y: negative when standing, approaches 0 or + at parallel
            ak_y,           # ankle_y - hip_y (drops as hips sink)
            min(knee_w / ank_w, 3.0),
        ])
        return np.asarray(feats, dtype=np.float32)

    if task == "pushup_stage":
        n, _ = _normalize_frame(coords, PUSHUP_LMS)
        feats = []
        for idx in PUSHUP_LMS:
            feats.extend(n[idx])
        le = _ang2(n[11], n[13], n[15]) / 180.0
        re = _ang2(n[12], n[14], n[16]) / 180.0
        ls_a = _ang2(n[13], n[11], n[23]) / 180.0
        rs_a = _ang2(n[14], n[12], n[24]) / 180.0
        pl_l = _ang2(n[11], n[23], n[27]) / 180.0
        pl_r = _ang2(n[12], n[24], n[28]) / 180.0
        sh_m = (0.5 * (n[11][0] + n[12][0]), 0.5 * (n[11][1] + n[12][1]))
        ak_m = (0.5 * (n[27][0] + n[28][0]), 0.5 * (n[27][1] + n[28][1]))
        wr_y = 0.5 * (n[15][1] + n[16][1])
        el_y = 0.5 * (n[13][1] + n[14][1])
        feats.extend([
            le, re, min(le, re), max(le, re),
            ls_a, rs_a, pl_l, pl_r,
            _horiz_tilt(sh_m, ak_m) / 90.0,
            wr_y - sh_m[1],
            el_y - sh_m[1],
        ])
        return np.asarray(feats, dtype=np.float32)

    if task == "plank_form":
        n, _ = _normalize_frame(coords, PLANK_LMS)
        feats = []
        for idx in PLANK_LMS:
            feats.extend(n[idx])
        bl_l = _ang2(n[11], n[23], n[27]) / 180.0
        bl_r = _ang2(n[12], n[24], n[28]) / 180.0
        off_l = _signed_hip_off(n[11], n[23], n[27])
        off_r = _signed_hip_off(n[12], n[24], n[28])
        lk = _ang2(n[23], n[25], n[27]) / 180.0
        rk = _ang2(n[24], n[26], n[28]) / 180.0
        le = _ang2(n[11], n[13], n[15]) / 180.0
        re = _ang2(n[12], n[14], n[16]) / 180.0
        sh_m = (0.5 * (n[11][0] + n[12][0]), 0.5 * (n[11][1] + n[12][1]))
        ak_m = (0.5 * (n[27][0] + n[28][0]), 0.5 * (n[27][1] + n[28][1]))
        feats.extend([
            bl_l, bl_r, 0.5 * (bl_l + bl_r),
            off_l, off_r, 0.5 * (off_l + off_r),
            lk, rk, le, re,
            _horiz_tilt(sh_m, ak_m) / 90.0,
            sh_m[1],       # shoulder_y - hip_y (0)
            -ak_m[1],      # hip_y (0) - ankle_y
        ])
        return np.asarray(feats, dtype=np.float32)

    if task == "bicep_form":
        n, _ = _normalize_frame(coords, BICEP_LMS)
        feats = []
        for idx in BICEP_LMS:
            feats.extend(n[idx])
        le = _ang2(n[11], n[13], n[15]) / 180.0
        re = _ang2(n[12], n[14], n[16]) / 180.0
        ua_l = _vert_tilt(n[11], n[13]) / 90.0
        ua_r = _vert_tilt(n[12], n[14]) / 90.0
        sh_m = (0.5 * (n[11][0] + n[12][0]), 0.5 * (n[11][1] + n[12][1]))
        feats.extend([
            le, re, min(le, re),
            ua_l, ua_r,
            _vert_tilt(sh_m, (0.0, 0.0)) / 90.0,
            sh_m[0], abs(sh_m[0]),
            n[0][0],
        ])
        return np.asarray(feats, dtype=np.float32)

    if task in ("lunge_stage", "lunge_err"):
        n, _ = _normalize_frame(coords, LUNGE_LMS)
        feats = []
        for idx in LUNGE_LMS:
            feats.extend(n[idx])
        lk = _ang2(n[23], n[25], n[27]) / 180.0
        rk = _ang2(n[24], n[26], n[28]) / 180.0
        lh_a = _ang2(n[11], n[23], n[25]) / 180.0
        rh_a = _ang2(n[12], n[24], n[26]) / 180.0
        sh_m = (0.5 * (n[11][0] + n[12][0]), 0.5 * (n[11][1] + n[12][1]))
        ank_split = abs(n[27][0] - n[28][0])
        kot_l = n[25][0] - n[31][0]
        kot_r = n[26][0] - n[32][0]
        hip_drop = max(n[27][1], n[28][1])
        feats.extend([
            lk, rk, min(lk, rk), max(lk, rk), abs(lk - rk),
            lh_a, rh_a,
            ank_split,
            kot_l, abs(kot_l),
            kot_r, abs(kot_r),
            hip_drop,
            _vert_tilt(sh_m, (0.0, 0.0)) / 90.0,
        ])
        return np.asarray(feats, dtype=np.float32)

    raise ValueError(f"Unknown ML task: {task}")


def landmarks_to_coords(lm_map: Dict[int, LandmarkPoint]) -> Dict[int, Tuple[float, float]]:
    out: Dict[int, Tuple[float, float]] = {}
    for idx, lm in lm_map.items():
        if lm.px != 0.0 or lm.py != 0.0:
            out[idx] = (float(lm.px), float(lm.py))
        else:
            out[idx] = (float(lm.x), float(lm.y))
    return out


class PureNumpyMLP:
    """Zero-dependency pure-NumPy MLP classifier loaded from exported .npz weights."""

    def __init__(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
        weights: List[np.ndarray],
        biases: List[np.ndarray],
        classes: List[str],
    ) -> None:
        self.mean = mean.astype(np.float32)
        self.scale = np.where(np.abs(scale) < 1e-8, 1.0, scale).astype(np.float32)
        self.weights = [w.astype(np.float32) for w in weights]
        self.biases = [b.astype(np.float32) for b in biases]
        self.classes = list(classes)

    def predict_proba(self, x: np.ndarray) -> Dict[str, float]:
        h = (x.astype(np.float32) - self.mean) / self.scale
        for i in range(len(self.weights) - 1):
            h = np.maximum(0.0, h @ self.weights[i] + self.biases[i])
        logits = h @ self.weights[-1] + self.biases[-1]

        if len(self.classes) == 2 and logits.size == 1:
            # Binary sigmoid output from sklearn MLPClassifier
            p1 = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(logits[0]))))))
            return {self.classes[0]: 1.0 - p1, self.classes[1]: p1}

        shifted = logits - np.max(logits)
        exp_v = np.exp(np.clip(shifted, -30.0, 30.0))
        probs = exp_v / np.sum(exp_v)
        return {self.classes[i]: float(probs[i]) for i in range(len(self.classes))}


class ExerciseMLEngine:
    """Loads all 6 trained exercise ML models once at startup for <0.1ms pure-NumPy inference."""

    def __init__(self, weights_path: Path = WEIGHTS_PATH, metrics_path: Path = METRICS_PATH) -> None:
        self.weights_path = weights_path
        self.metrics_path = metrics_path
        self.models: Dict[str, PureNumpyMLP] = {}
        self.metrics: Dict[str, object] = {}
        self._load()

    def _load(self) -> None:
        if not self.weights_path.exists():
            return
        data = np.load(str(self.weights_path), allow_pickle=False)
        tasks = list(data["tasks"].tolist())
        for task in tasks:
            n_layers = int(data[f"{task}__n_layers"][0])
            weights = [data[f"{task}__W{i}"] for i in range(n_layers)]
            biases = [data[f"{task}__b{i}"] for i in range(n_layers)]
            classes = [str(c) for c in data[f"{task}__classes"].tolist()]
            self.models[task] = PureNumpyMLP(
                mean=data[f"{task}__mean"],
                scale=data[f"{task}__scale"],
                weights=weights,
                biases=biases,
                classes=classes,
            )
        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    @property
    def ready(self) -> bool:
        return len(self.models) >= 5

    def predict(self, task: str, lm_map: Dict[int, LandmarkPoint]) -> Optional[Tuple[str, float, Dict[str, float]]]:
        """Return (predicted_label, confidence, class_probabilities) or None if unavailable."""
        model = self.models.get(task)
        if model is None:
            return None
        coords = landmarks_to_coords(lm_map)
        feats = extract_features(task, coords)
        probs = model.predict_proba(feats)
        best_lbl = max(probs, key=probs.get)  # type: ignore[arg-type]
        return best_lbl, probs[best_lbl], probs


# Shared singleton loaded once per process
exercise_ml = ExerciseMLEngine()
