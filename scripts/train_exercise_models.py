"""Offline Training & Benchmarking Pipeline for FitForm Exercise ML Models.

Trains 6 viewpoint- & scale-invariant neural network (MLP) classifiers on 95,000+ real
labeled MediaPipe exercise frames across all 5 exercises, evaluates on untouched held-out
test sets, and exports pure-NumPy weights into models/exercise_ml_weights.npz.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.modules.exercise_ml import (
    BICEP_LMS,
    LUNGE_LMS,
    METRICS_PATH,
    PLANK_LMS,
    PUSHUP_LMS,
    SQUAT_LMS,
    WEIGHTS_PATH,
    extract_features,
    mirror_coords_dict,
)

DATASET_DIR = Path(
    r"C:\Users\Arinjay\.gemini\antigravity\brain\d8facf35-6027-4bd3-99b6-a9c5da6688bb\scratch\datasets"
)

NAME_TO_IDX = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}


def load_ngoquocbao_csv(path: Path, task: str, augment_mirror: bool = False) -> Tuple[np.ndarray, List[str]]:
    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # Identify available named landmarks in header
        present = [name for name in NAME_TO_IDX if f"{name}_x" in (reader.fieldnames or [])]
        for row in reader:
            lbl = (row.get("label") or "").strip()
            if not lbl:
                continue
            coords: Dict[int, Tuple[float, float]] = {}
            valid = True
            for name in present:
                try:
                    x = float(row[f"{name}_x"])
                    y = float(row[f"{name}_y"])
                except (ValueError, TypeError):
                    valid = False
                    break
                coords[NAME_TO_IDX[name]] = (x, y)
            if not valid:
                continue
            X_list.append(extract_features(task, coords))
            y_list.append(lbl)
            if augment_mirror:
                X_list.append(extract_features(task, mirror_coords_dict(coords)))
                y_list.append(lbl)
    return np.vstack(X_list), y_list


def load_michistalin_pushup() -> Tuple[np.ndarray, List[str], np.ndarray, List[str]]:
    """Load real Push-up down/up 33-landmark MediaPipe CSVs with clean 80/20 stratified split."""
    raw_coords: List[Dict[int, Tuple[float, float]]] = []
    raw_labels: List[str] = []

    for fname, lbl in (("pushup_push_down.csv", "down"), ("pushup_push_up.csv", "up")):
        p = DATASET_DIR / fname
        with p.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 100:
                    continue
                try:
                    vals = [float(v) for v in row[1:100]]
                except ValueError:
                    continue
                coords: Dict[int, Tuple[float, float]] = {}
                for idx in PUSHUP_LMS:
                    coords[idx] = (vals[idx * 3], vals[idx * 3 + 1])
                raw_coords.append(coords)
                raw_labels.append(lbl)

    c_tr, c_te, y_tr_raw, y_te = train_test_split(
        raw_coords, raw_labels, test_size=0.20, random_state=42, stratify=raw_labels
    )

    rng = np.random.default_rng(42)
    X_tr_list: List[np.ndarray] = []
    y_tr_list: List[str] = []
    for coords, lbl in zip(c_tr, y_tr_raw):
        X_tr_list.append(extract_features("pushup_stage", coords))
        y_tr_list.append(lbl)
        # Mirror augmentation + subtle realistic landmark jitter augmentation on training split ONLY
        mirrored = mirror_coords_dict(coords)
        X_tr_list.append(extract_features("pushup_stage", mirrored))
        y_tr_list.append(lbl)
        for base_c in (coords, mirrored):
            for _ in range(2):
                # Small realistic pose noise (~1% of torso scale)
                sh_m = (0.5 * (base_c[11][0] + base_c[12][0]), 0.5 * (base_c[11][1] + base_c[12][1]))
                hp_m = (0.5 * (base_c[23][0] + base_c[24][0]), 0.5 * (base_c[23][1] + base_c[24][1]))
                scale = max(np.hypot(sh_m[0] - hp_m[0], sh_m[1] - hp_m[1]), 1.0)
                noisy = {
                    k: (v[0] + float(rng.normal(0, 0.012 * scale)), v[1] + float(rng.normal(0, 0.012 * scale)))
                    for k, v in base_c.items()
                }
                X_tr_list.append(extract_features("pushup_stage", noisy))
                y_tr_list.append(lbl)

    X_te = np.vstack([extract_features("pushup_stage", c) for c in c_te])
    return np.vstack(X_tr_list), y_tr_list, X_te, list(y_te)


def train_one_task(
    task: str,
    X_train: np.ndarray,
    y_train: List[str],
    X_test: np.ndarray,
    y_test: List[str],
    hidden: Tuple[int, ...] = (96, 48),
) -> Tuple[StandardScaler, MLPClassifier, dict]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    clf = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=2e-3,
        batch_size=min(256, max(32, len(X_train) // 20)),
        learning_rate_init=1e-3,
        max_iter=120,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=12,
        random_state=42,
    )
    clf.fit(X_tr_s, y_train)
    preds = clf.predict(X_te_s)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))

    info = {
        "task": task,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "feature_dim": int(X_train.shape[1]),
        "classes": [str(c) for c in clf.classes_.tolist()],
        "test_accuracy": round(acc * 100.0, 2),
        "test_macro_f1": round(f1 * 100.0, 2),
        "epochs": int(clf.n_iter_),
    }
    print(
        f"[{task:13s}] train={info['train_samples']:6d} | test={info['test_samples']:4d} | "
        f"dim={info['feature_dim']:2d} | Test Acc={info['test_accuracy']:6.2f}% | "
        f"Macro F1={info['test_macro_f1']:6.2f}% | classes={info['classes']}"
    )
    return scaler, clf, info


def main() -> None:
    npz_payload: Dict[str, np.ndarray] = {}
    metrics_report: Dict[str, dict] = {}
    tasks_trained: List[str] = []

    jobs = [
        ("squat_stage", "squat_train.csv", "squat_test.csv", (96, 48)),
        ("plank_form", "plank_train.csv", "plank_test.csv", (128, 64)),
        ("bicep_form", "bicep_train.csv", "bicep_test.csv", (96, 48)),
        ("lunge_stage", "lunge_stage_train.csv", "lunge_stage_test.csv", (128, 64)),
        ("lunge_err", "lunge_err_train.csv", "lunge_err_test.csv", (128, 64)),
    ]

    for task, tr_file, te_file, hidden in jobs:
        X_tr, y_tr = load_ngoquocbao_csv(DATASET_DIR / tr_file, task, augment_mirror=True)
        X_te, y_te = load_ngoquocbao_csv(DATASET_DIR / te_file, task, augment_mirror=False)
        scaler, clf, info = train_one_task(task, X_tr, y_tr, X_te, y_te, hidden=hidden)
        _pack(npz_payload, task, scaler, clf)
        metrics_report[task] = info
        tasks_trained.append(task)

    # Push-up model on real MichistaLin dataset
    X_tr, y_tr, X_te, y_te = load_michistalin_pushup()
    scaler, clf, info = train_one_task("pushup_stage", X_tr, y_tr, X_te, y_te, hidden=(64, 32))
    _pack(npz_payload, "pushup_stage", scaler, clf)
    metrics_report["pushup_stage"] = info
    tasks_trained.append("pushup_stage")

    npz_payload["tasks"] = np.array(tasks_trained)
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(WEIGHTS_PATH), **npz_payload)
    METRICS_PATH.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")

    size_kb = WEIGHTS_PATH.stat().st_size / 1024.0
    print(f"\nSaved compressed pure-NumPy ML weights -> {WEIGHTS_PATH} ({size_kb:.1f} KB)")
    print(f"Saved held-out benchmark metrics       -> {METRICS_PATH}")


def _pack(payload: Dict[str, np.ndarray], task: str, scaler: StandardScaler, clf: MLPClassifier) -> None:
    payload[f"{task}__mean"] = scaler.mean_.astype(np.float32)
    payload[f"{task}__scale"] = scaler.scale_.astype(np.float32)
    payload[f"{task}__classes"] = np.array([str(c) for c in clf.classes_])
    payload[f"{task}__n_layers"] = np.array([len(clf.coefs_)], dtype=np.int32)
    for i, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        payload[f"{task}__W{i}"] = w.astype(np.float32)
        payload[f"{task}__b{i}"] = b.astype(np.float32)


if __name__ == "__main__":
    main()
