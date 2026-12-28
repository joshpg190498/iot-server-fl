"""fl_edge.settings — platform settings: .env on the server, run config per run.

Where a value comes from (first match wins):
  1. --run-config of this run (flwr run ... --run-config "calibration-rounds=2")
  2. .env of the server (see .env.example), as FL_<KEY>: calibration-rounds -> FL_CALIBRATION_ROUNDS
  3. the default in SETTINGS below

Only the keys left empty ("") in pyproject.toml [tool.flwr.app.config] are read from
.env: Flower always fills the run config with the pyproject values, so a key with a
value there would hide the .env.

The .env reaches the ServerApp because docker-compose.deploy.yml loads it into the
SuperLink container, and the ServerApp process inherits its environment.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Mapping, Tuple


def as_bool(value: Any) -> bool:
    """true/false from pyproject (bool) or from an environment variable (str)."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


# key -> (default, cast, description)
SETTINGS: Dict[str, Tuple[Any, Callable[[Any], Any], str]] = {
    # Local training
    "local-time-budget-s": (60.0, float, "seconds of local training per round (0 = no limit)"),
    "local-momentum": (0.9, float, "momentum of local SGD (FedNova uses it to normalize)"),
    "proximal-mu": (0.01, float, "FedProx proximal term (only strategy fedprox uses it)"),
    # Data
    "num-partitions": (0, int, "data partitions (0 = one per connected node)"),
    "data-source": ("", str, "'partition' or 'local' ('' = decided by FEDSBC_ENV)"),
    # Health formula
    "gamma": (0.0, float, "weight exponent (0 = FedAvg)"),
    "lambda": (2.0, float, "health decay: h = exp(-lambda * s)"),
    "alpha-work": (0.5, float, "weight of work deficit vs hardware causes"),
    # Device baseline (step 2)
    "calibration-rounds": (1, int, "first rounds with neutral weights that measure the baseline"),
    "reuse-baseline": (False, as_bool, "with calibration-rounds=0, reuse the last saved baseline"),
    # Telemetry (step 3)
    "telemetry-grace-s": (5.0, float, "wait for the last samples before aggregating"),
    "telemetry-max-age-s": (120.0, float, "use the last known telemetry if it is newer than this"),
    "telemetry-missing-hw-stress": (0.5, float, "hardware stress of a node with no telemetry (-1 = neutral)"),
    # Registry and persistence
    "persist-rounds": (True, as_bool, "save rounds and updates in ROUND_FL / UPDATES_FL"),
    # Experiment campaign (step 5): labels of the run, set by the campaign runner
    "campaign": ("", str, "campaign name (results/<campaign>/<run_id>/); '' = adhoc"),
    # Campaign runs only (set by fl_edge.campaign through --run-config, never in .env)
    "expected-devices": ("", str, "comma list: the run needs exactly these devices; '' = any"),
    "abort-on-failure": (False, as_bool, "stop the run (status invalid) when a node fails"),
    "dirichlet-alpha": (0.5, float, "non-IID level of the partitions (Dirichlet alpha); 0 = IID"),
    "leave-one-out": (True, as_bool, "measure each update on the server validation set"),
    "block": ("", str, "block of the campaign design (A, B, C, D...)"),
    "stress-profile": ("none", str, "induced stress: none | intermittent | persistent"),
    "target-accuracy": (0.85, float, "test accuracy that counts as converged (H2)"),
    "mlflow-experiment": ("fedsbc", str, "MLflow experiment name"),
}


def env_name(key: str) -> str:
    return "FL_" + key.upper().replace("-", "_")


def get(run: Mapping[str, Any], key: str) -> Any:
    """Value of a setting for this run (run config > .env > default)."""
    default, cast, _ = SETTINGS[key]
    value = run.get(key)
    if value is not None and value != "":
        return cast(value)
    env = os.getenv(env_name(key))
    if env is not None and env.strip() != "":
        return cast(env.strip())
    return default


def describe(run: Mapping[str, Any]) -> str:
    """One line per setting with its value and origin (for the server log)."""
    lines = []
    for key in SETTINGS:
        value = run.get(key)
        if value is not None and value != "":
            origin = "run-config"
        elif os.getenv(env_name(key), "").strip():
            origin = ".env"
        else:
            origin = "default"
        lines.append(f"[config]   {key:<28} = {get(run, key)!r:<10} ({origin})")
    return "\n".join(lines)
