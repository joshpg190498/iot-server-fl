"""Datasets served by the platform (dev mode experiments).

A dataset is prepared ONCE on the server:
    uv run python -m fl_edge.datasets.prepare har
which downloads it (Kaggle by default), converts it to arrays, makes the
train / validation / test split and stores it in the S3 bucket `fedsbc-datasets`:
    <name>/<version>/train.npz, val.npz, test.npz   (arrays x, y, g)
    <name>/<version>/meta.json                       (provenance, split, classes)

Split by GROUP (person, for HAR) so no person is in two sets:
    test       = official test split (untouched, comparable with the literature)
    validation = `val_groups` persons taken from the official train split with a
                 fixed seed (the same in every run); used only by the server for the
                 leave-one-out quality of each update
    train      = the rest; split among devices per run (fl_edge.datasets.partition)

To add a dataset later (more Kaggle datasets for validation): add a converter
module like har.py and one DatasetSpec entry below.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from fl_edge import storage
from fl_edge.datasets import har

Split = Tuple[np.ndarray, np.ndarray, np.ndarray]   # x, y, g (group / person)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    kaggle: str
    converter: Callable[[str], Dict[str, Split]]
    input_shape: Tuple[int, ...]
    classes: List[str]
    version: str = "v1"
    val_groups: int = 3
    val_seed: int = 2026
    citation: str = ""
    license: str = ""


SPECS: Dict[str, DatasetSpec] = {
    "har": DatasetSpec(
        name="har",
        kaggle="uciml/human-activity-recognition-with-smartphones",
        converter=har.convert,
        input_shape=(har.NUM_FEATURES,),
        classes=har.CLASSES,
        citation=("Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., Parra, X. (2012). Human Activity "
                  "Recognition Using Smartphones. UCI Machine Learning Repository. "
                  "https://doi.org/10.24432/C54S4K"),
        license="CC BY 4.0",
    ),
}


@dataclass
class Bundle:
    spec: DatasetSpec
    train: Split
    val: Split
    test: Split
    meta: Dict = field(default_factory=dict)


def is_served(name: str) -> bool:
    """True for datasets prepared on the server and delivered by the gateway."""
    return name in SPECS


def _key(spec: DatasetSpec, part: str) -> str:
    return f"{spec.name}/{spec.version}/{part}"


def split_by_groups(train: Split, n_val: int, seed: int) -> Tuple[Split, Split, List[int]]:
    x, y, g = train
    groups = np.unique(g)
    rng = np.random.default_rng(seed)
    val_groups = sorted(rng.choice(groups, size=n_val, replace=False).tolist())
    mask = np.isin(g, val_groups)
    return (x[~mask], y[~mask], g[~mask]), (x[mask], y[mask], g[mask]), val_groups


def prepare(name: str, local: Optional[str] = None, upload: bool = True) -> Bundle:
    from fl_edge.datasets.sources import fetch

    spec = SPECS[name]
    folder, source = fetch(spec.kaggle, local)
    raw = spec.converter(folder)
    train, val, val_groups = split_by_groups(raw["train"], spec.val_groups, spec.val_seed)
    test = raw["test"]
    parts = {"train": train, "val": val, "test": test}
    blobs = {p: storage.npz_bytes(x=s[0], y=s[1], g=s[2]) for p, s in parts.items()}
    meta = {
        "name": spec.name, "version": spec.version, "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source, "citation": spec.citation, "license": spec.license,
        "classes": spec.classes, "input_shape": list(spec.input_shape),
        "split": {
            "rule": "by group (person); test = official test split; validation = groups from train",
            "val_groups": val_groups, "val_seed": spec.val_seed,
            **{p: {"samples": int(len(s[1])), "groups": int(len(np.unique(s[2]))),
                   "class_counts": np.bincount(s[1], minlength=len(spec.classes)).tolist()}
               for p, s in parts.items()},
        },
        "sha256": {p: storage.sha256(b) for p, b in blobs.items()},
    }
    meta_bytes = json.dumps(meta, indent=2).encode()
    for p, b in blobs.items():
        _cache_write(spec, f"{p}.npz", b)
    _cache_write(spec, "meta.json", meta_bytes)
    if upload:
        s3 = storage.client()
        for p, b in blobs.items():
            storage.put("datasets", _key(spec, f"{p}.npz"), b, s3)
        storage.put("datasets", _key(spec, "meta.json"), meta_bytes, s3)
    return Bundle(spec, train, val, test, meta)


def _cache_write(spec: DatasetSpec, part: str, data: bytes) -> None:
    import os

    path = os.path.join(storage.cache_dir("datasets"), _key(spec, part))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def load(name: str) -> Bundle:
    """Prepared dataset, from the local cache or from S3."""
    spec = SPECS[name]
    try:
        meta = json.loads(storage.read_cached("datasets", _key(spec, "meta.json")))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"el dataset '{name}' no está preparado ({exc}). Ejecuta en el servidor:\n"
            f"  uv run python -m fl_edge.datasets.prepare {name}") from exc
    splits = {}
    for p in ("train", "val", "test"):
        arrays = storage.load_npz(storage.read_cached("datasets", _key(spec, f"{p}.npz"),
                                                      meta["sha256"][p]))
        splits[p] = (arrays["x"], arrays["y"], arrays["g"])
    return Bundle(spec, splits["train"], splits["val"], splits["test"], meta)
