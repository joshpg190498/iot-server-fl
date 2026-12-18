"""Per-run data partitions for served datasets (HAR, ...).

At the start of a run the server splits the train set among the connected devices
with Dirichlet(alpha) over the classes and the run seed, so every strategy with the
same seed sees exactly the same data (paired comparison). Each part is uploaded to
    fedsbc-datasets/runs/<run_id>/<DEVICE>/train.npz
and the device downloads only its own folder through the artifact gateway.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from fl_edge import storage

MAX_TRIES = 200


def dirichlet_indices(y: np.ndarray, n_parts: int, alpha: float, seed: int,
                      min_size: int = 64) -> List[np.ndarray]:
    """Indices per part. alpha <= 0 means IID. Draws again (seed + try) until every
    part has at least min_size samples: deterministic for a given seed."""
    classes = np.unique(y)
    for attempt in range(MAX_TRIES):
        rng = np.random.default_rng(seed + attempt * 7919)
        if alpha <= 0:
            perm = rng.permutation(len(y))
            parts = [np.sort(p) for p in np.array_split(perm, n_parts)]
        else:
            buckets: List[List[int]] = [[] for _ in range(n_parts)]
            for c in classes:
                idx = np.where(y == c)[0]
                rng.shuffle(idx)
                props = rng.dirichlet(alpha * np.ones(n_parts))
                cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
                for i, chunk in enumerate(np.split(idx, cuts)):
                    buckets[i].extend(chunk.tolist())
            parts = [np.sort(np.asarray(b, dtype=np.int64)) for b in buckets]
        if min(len(p) for p in parts) >= min_size:
            return parts
    raise RuntimeError(f"no se logró una partición con al menos {min_size} muestras por nodo "
                       f"(alpha={alpha}, {n_parts} nodos); usa un alpha mayor")


def make_run_partitions(x: np.ndarray, y: np.ndarray, devices: List[str], alpha: float,
                        seed: int, run_id: str, num_classes: int, upload: bool = True) -> Dict[str, Dict]:
    """{device: {key, sha256, samples, class_counts}} in the order of `devices`."""
    parts = dirichlet_indices(y, len(devices), alpha, seed)
    s3 = storage.client() if upload else None
    out: Dict[str, Dict] = {}
    for dev, idx in zip(devices, parts):
        data = storage.npz_bytes(x=x[idx], y=y[idx])
        key = f"runs/{run_id}/{dev}/train.npz"
        sha = storage.put("datasets", key, data, s3) if upload else storage.sha256(data)
        out[dev] = {"key": key, "sha256": sha, "samples": int(len(idx)),
                    "class_counts": np.bincount(y[idx], minlength=num_classes).tolist()}
    return out
