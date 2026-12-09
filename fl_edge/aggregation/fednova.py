"""FedNova aggregation (Wang et al., NeurIPS 2020), pure NumPy.

Problem it solves (objective inconsistency): nodes that do more local steps send
longer updates. A plain weighted average (FedAvg) then drifts towards the objective
of the nodes that train more, even if all of them are healthy. FedNova normalizes
each update by the amount of local work before averaging.

Local optimizer assumed by this file: SGD with momentum rho, momentum reset at the
start of every round (fl_edge/task.py recompiles the optimizer each round).

For node k with tau_k local steps:
    a_k     = (tau_k - rho * (1 - rho**tau_k) / (1 - rho)) / (1 - rho)   (= tau_k if rho = 0)
    delta_k = w_global - w_k                     (its cumulative update)
    p_k     = omega_k / sum_j omega_j            (omega_k = n_k for FedNova;
                                                  n_k * h_k**gamma for FedNova + health)
    tau_eff = sum_k p_k * a_k
    w_new   = w_global - tau_eff * sum_k p_k * delta_k / a_k

If every node does the same number of steps, a_k is equal for all and w_new is the
plain weighted average sum_k p_k * w_k (FedAvg). The health weights of the proposal
only change p_k, so they combine with FedNova without touching its normalization.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np


def momentum_norm(tau: float, rho: float) -> float:
    """||a||_1 for local SGD with momentum rho after tau steps (FedNova, local momentum)."""
    if tau <= 0:
        return 0.0
    if not 0.0 <= rho < 1.0:
        raise ValueError(f"momentum must be in [0, 1); got {rho}")
    if rho == 0.0:
        return float(tau)
    return (tau - rho * (1.0 - rho ** tau) / (1.0 - rho)) / (1.0 - rho)


def fednova_aggregate(
    global_weights: Sequence[np.ndarray],
    local_weights: Sequence[Sequence[np.ndarray]],
    omegas: Sequence[float],
    taus: Sequence[float],
    rho: float = 0.9,
) -> List[np.ndarray]:
    """New global weights. Nodes with tau <= 0 or omega <= 0 are left out."""
    if len(local_weights) != len(omegas) or len(omegas) != len(taus):
        raise ValueError("local_weights, omegas and taus must have the same length")

    keep = [i for i in range(len(taus)) if taus[i] > 0 and omegas[i] > 0]
    if not keep:
        raise ValueError("no node with local steps and positive weight to aggregate")

    total = float(sum(omegas[i] for i in keep))
    p = {i: omegas[i] / total for i in keep}
    a = {i: momentum_norm(taus[i], rho) for i in keep}
    tau_eff = sum(p[i] * a[i] for i in keep)

    new_weights: List[np.ndarray] = []
    for layer, g in enumerate(global_weights):
        g64 = np.asarray(g, dtype=np.float64)
        if not np.issubdtype(np.asarray(g).dtype, np.floating):
            # Non-float arrays (counters...) are not averaged: keep the global value
            new_weights.append(np.asarray(g))
            continue
        step = np.zeros_like(g64)
        for i in keep:
            delta = g64 - np.asarray(local_weights[i][layer], dtype=np.float64)
            step += p[i] * delta / a[i]
        new_weights.append((g64 - tau_eff * step).astype(np.asarray(g).dtype))
    return new_weights
