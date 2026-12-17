"""Quality of each local update (pure numpy, no Flower).

For node k with local model w_k, global model w_g and aggregated model w_new:
    update_k   = w_k - w_g
    update_agg = w_new - w_g
    norm_k     = ||update_k||                       (how far the node moved)
    cosine_k   = cos(update_k, update_agg)          (agreement with the federation)

These are cheap (one pass over the weights) and are saved for every node and round.
They support the correlation analysis between health and update quality (H4,
`combined_fit`). The leave-one-out loss change needs an evaluation set and is
computed on the server in the next step.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np


def _flat(arrays: Sequence[np.ndarray]) -> np.ndarray:
    parts = [np.asarray(a, dtype=np.float64).ravel() for a in arrays
             if np.issubdtype(np.asarray(a).dtype, np.floating)]
    return np.concatenate(parts) if parts else np.zeros(0)


def update_quality(global_w: Sequence[np.ndarray], local_ws: List[Sequence[np.ndarray]],
                   new_w: Sequence[np.ndarray]) -> List[Tuple[Optional[float], Optional[float]]]:
    """(norm_k, cosine_k) for each local model. None where it cannot be computed."""
    g = _flat(global_w)
    agg = _flat(new_w) - g
    agg_norm = float(np.linalg.norm(agg))
    out = []
    for w in local_ws:
        u = _flat(w) - g
        if u.shape != g.shape:
            out.append((None, None))
            continue
        n = float(np.linalg.norm(u))
        cos = float(np.dot(u, agg) / (n * agg_norm)) if n > 0 and agg_norm > 0 else None
        out.append((n, cos))
    return out
