"""Strategy registry: choose the aggregation by name in the run config.

    strategy = get_strategy("fednova", fraction_train=1.0, min_train_nodes=2, ...)

Experiment matrix (all of them record the telemetry of every node, so the analysis
can compare the same signals across strategies):

    name                 averaging   health weights   local proximal term
    -------------------  ----------  ---------------  -------------------
    fedavg               FedAvg      no  (gamma = 0)  no       baseline
    fedprox              FedAvg      no  (gamma = 0)  yes (mu) baseline
    fednova              FedNova     no  (gamma = 0)  no       baseline
    telemetry_weighted   FedAvg      yes (gamma)      no       PROPOSAL
    fednova_health       FedNova     yes (gamma)      no       proposal on FedNova

Variants of the proposal (ablation of the health formula, FedAvg averaging):
    telemetry_combined = telemetry_weighted, telemetry_work (only work deficit),
    telemetry_hw (only hardware causes).

Baselines force gamma = 0 whatever FL_GAMMA says, and only fedprox gets a proximal
term, so a run named "fedavg" is always plain FedAvg.

fedavg_flower is Flower's own FedAvg (no telemetry, no database): reference only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

try:
    from flwr.serverapp.strategy import FedAvg, Strategy
except ImportError:  # pragma: no cover
    from flwr.server.strategy import FedAvg, Strategy

from fl_edge.strategy import TelemetryWeightedFedAvg, TelemetryWeightedFedNova


@dataclass(frozen=True)
class StrategySpec:
    factory: Callable[..., "Strategy"]
    health: bool                 # uses the health weights (gamma from the settings)
    proximal: bool = False       # clients add the FedProx proximal term
    variant: Optional[str] = None


_REGISTRY: Dict[str, StrategySpec] = {
    # Baselines
    "fedavg": StrategySpec(TelemetryWeightedFedAvg, health=False),
    "fedprox": StrategySpec(TelemetryWeightedFedAvg, health=False, proximal=True),
    "fednova": StrategySpec(TelemetryWeightedFedNova, health=False),
    # Proposal
    "telemetry_weighted": StrategySpec(TelemetryWeightedFedAvg, health=True, variant="combined"),
    "fednova_health": StrategySpec(TelemetryWeightedFedNova, health=True, variant="combined"),
    # Ablation of the health formula
    "telemetry_combined": StrategySpec(TelemetryWeightedFedAvg, health=True, variant="combined"),
    "telemetry_work": StrategySpec(TelemetryWeightedFedAvg, health=True, variant="work"),
    "telemetry_hw": StrategySpec(TelemetryWeightedFedAvg, health=True, variant="hw"),
    # Reference: Flower's FedAvg, without telemetry
    "fedavg_flower": StrategySpec(FedAvg, health=False),
}

# Settings that only the strategies of the platform understand
_PLATFORM_KEYS = ("gamma", "variant", "lam", "alpha", "health_overrides", "db_url", "model_name",
                  "run_id", "strategy_name", "telemetry_grace_s", "telemetry_max_age_s", "persist",
                  "calibration_rounds", "reuse_baseline", "proximal_mu", "local_momentum")


def available_strategies() -> list[str]:
    return sorted(_REGISTRY.keys())


def is_platform_strategy(name: str) -> bool:
    """True for the strategies that read telemetry (all except fedavg_flower)."""
    spec = _REGISTRY.get(name.lower().strip())
    return spec is not None and spec.factory is not FedAvg


def uses_health(name: str) -> bool:
    spec = _REGISTRY.get(name.lower().strip())
    return bool(spec and spec.health)


# Kept for older callers: "a strategy that reads telemetry"
is_telemetry_strategy = is_platform_strategy


def get_strategy(name: str, **cfg: Any) -> "Strategy":
    """Instance of strategy `name`. Baselines get gamma = 0 and no proximal term
    unless they are FedProx, whatever the settings say."""
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(f"Estrategia desconocida: '{name}'. Disponibles: {available_strategies()}")
    spec = _REGISTRY[key]
    cfg = dict(cfg)
    if spec.factory is FedAvg:
        for k in _PLATFORM_KEYS:
            cfg.pop(k, None)
        return FedAvg(**cfg)
    if not spec.health:
        cfg["gamma"] = 0.0
    if not spec.proximal:
        cfg["proximal_mu"] = 0.0
    if spec.variant:
        cfg["variant"] = spec.variant
    cfg["strategy_name"] = key
    return spec.factory(**cfg)
