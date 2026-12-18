"""UCI HAR (Human Activity Recognition Using Smartphones) -> arrays.

Kaggle copy: uciml/human-activity-recognition-with-smartphones (train.csv and
test.csv: 561 features + `subject` + `Activity`). The original UCI layout
(X_train.txt, y_train.txt, subject_train.txt, ...) is also accepted, so a manual
download from either site works.

Output: x (float32, N x 561), y (int64, 0..5), g (subject id, int64) for the
official train (21 subjects) and test (9 subjects) splits.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

# Official UCI order (activity_labels.txt): label k+1 -> index k
CLASSES: List[str] = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
                      "SITTING", "STANDING", "LAYING"]
NUM_FEATURES = 561


def _find(folder: str, name: str) -> Optional[str]:
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower() == name.lower():
                return os.path.join(root, f)
    return None


def _label_index(value: str) -> int:
    v = value.strip().upper().replace(" ", "_")
    if v in CLASSES:
        return CLASSES.index(v)
    if v.isdigit() and 1 <= int(v) <= 6:   # numeric labels (UCI style)
        return int(v) - 1
    raise ValueError(f"actividad desconocida: {value!r}")


def _read_kaggle_csv(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        lower = [h.strip().lower() for h in header]
        if "subject" not in lower or "activity" not in lower:
            raise ValueError(f"{path}: faltan las columnas 'subject' y/o 'Activity'")
        i_sub, i_act = lower.index("subject"), lower.index("activity")
        feat_idx = [i for i in range(len(header)) if i not in (i_sub, i_act)]
        xs, ys, gs = [], [], []
        for row in reader:
            if not row:
                continue
            xs.append([float(row[i]) for i in feat_idx])
            ys.append(_label_index(row[i_act]))
            gs.append(int(float(row[i_sub])))
    x = np.asarray(xs, dtype=np.float32)
    if x.shape[1] != NUM_FEATURES:
        raise ValueError(f"{path}: {x.shape[1]} características, se esperaban {NUM_FEATURES}")
    return x, np.asarray(ys, dtype=np.int64), np.asarray(gs, dtype=np.int64)


def _read_uci(folder: str, split: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    xp, yp, sp = (_find(folder, f"X_{split}.txt"), _find(folder, f"y_{split}.txt"),
                  _find(folder, f"subject_{split}.txt"))
    if not (xp and yp and sp):
        return None
    x = np.loadtxt(xp, dtype=np.float32)
    y = np.loadtxt(yp, dtype=np.int64) - 1
    g = np.loadtxt(sp, dtype=np.int64)
    return x, y, g


def convert(folder: str) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{'train': (x, y, g), 'test': (x, y, g)} from a Kaggle or UCI folder."""
    out = {}
    for split in ("train", "test"):
        csv_path = _find(folder, f"{split}.csv")
        data = _read_kaggle_csv(csv_path) if csv_path else _read_uci(folder, split)
        if data is None:
            raise FileNotFoundError(f"no se encontró {split}.csv (Kaggle) ni X_{split}.txt (UCI) en {folder}")
        x, y, g = data
        if not (len(x) == len(y) == len(g)):
            raise ValueError(f"{split}: tamaños distintos ({len(x)}, {len(y)}, {len(g)})")
        out[split] = (x, y, g)
    overlap = set(out["train"][2].tolist()) & set(out["test"][2].tolist())
    if overlap:
        raise ValueError(f"personas en train y test a la vez: {sorted(overlap)}")
    return out
