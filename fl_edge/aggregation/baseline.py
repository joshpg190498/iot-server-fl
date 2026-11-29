"""Device baseline (v3 of the formula): separate capacity from state.

A Pi 3 is slower than a Pi 4 by design (capacity). The weight must not punish that,
only a device that works worse than its own normal (state: throttling, contention,
memory pressure). So each device is compared with itself:

  1. Calibration: the first `calibration_rounds` rounds of a run are trained with
     neutral weights (same as FedAvg) and without induced stress. For each device we
     record its training speed (steps per second) and its normal PSI.
  2. The baseline is the median over the calibration rounds. It is saved in
     DEVICE_BASELINE (per device and model) for traceability and reuse.
  3. After calibration, the health formula uses it (fl_edge/aggregation/health.py):
     expected steps from r_k⁰, PSI as excess over the base, thermal range by class.

Pure Python except the small DB helpers at the end (psycopg connection passed in).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

# Thermal range [lo, hi] in °C by hardware class (DEVICES.HW_CLASS), mapped to [0, 1].
# Sources: Raspberry Pi documentation (config.txt, temp_soft_limit / temp_limit):
#   - all models throttle near temp_limit (85 °C); Pi 4 firmware starts reducing at 80 °C;
#   - Pi 3 B+ has a soft limit at 60 °C (1.4 -> 1.2 GHz).
THERMAL_RANGES: Dict[str, Tuple[float, float]] = {
    "pi4": (70.0, 85.0),
    "pi3b": (70.0, 85.0),
    "pi3bplus": (55.0, 75.0),
}


def thermal_range(hw_class: Optional[str]) -> Optional[Tuple[float, float]]:
    """Thermal range of a hardware class; None = use the default of HealthConfig."""
    if not hw_class:
        return None
    return THERMAL_RANGES.get(hw_class.strip().lower())


@dataclass
class Baseline:
    device: str
    steps_per_sec: float
    cpu_psi: Optional[float]
    mem_psi: Optional[float]
    temp_max: Optional[float]
    rounds: int


def train_rate(steps_done: Optional[float], t_start: Optional[float],
               t_end: Optional[float]) -> Optional[float]:
    """Steps per second of one local training (None if data is missing)."""
    if steps_done is None or t_start is None or t_end is None:
        return None
    duration = t_end - t_start
    if duration <= 0 or steps_done <= 0:
        return None
    return steps_done / duration


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]
    return statistics.median(clean) if clean else None


class Calibration:
    """Collects the calibration rounds and builds one baseline per device."""

    def __init__(self) -> None:
        self._samples: Dict[str, List[Dict[str, Optional[float]]]] = {}

    def add(self, row: Dict) -> None:
        """row: a node row of the strategy (device_label, steps_done, t_start, ...)."""
        device = row.get("device_label") or ""
        rate = train_rate(row.get("steps_done"), row.get("t_start"), row.get("t_end"))
        if not device or rate is None:
            return
        self._samples.setdefault(device, []).append({
            "rate": rate,
            "cpu_psi": row.get("cpu_psi"),
            "mem_psi": row.get("mem_psi"),
            "temp_max": row.get("temp_max"),
        })

    def baselines(self) -> Dict[str, Baseline]:
        out: Dict[str, Baseline] = {}
        for device, samples in self._samples.items():
            out[device] = Baseline(
                device=device,
                steps_per_sec=_median(s["rate"] for s in samples),
                cpu_psi=_median(s["cpu_psi"] for s in samples),
                mem_psi=_median(s["mem_psi"] for s in samples),
                temp_max=_median(s["temp_max"] for s in samples),
                rounds=len(samples),
            )
        return out


# ------------------------------------------------------------------ DB helpers
# Require 006_device_baseline.sql. They raise; the strategy decides what to do.

def save_baselines(conn, model_name: str, run_id: str, baselines: Dict[str, Baseline]) -> None:
    with conn.cursor() as cur:
        for b in baselines.values():
            cur.execute("SELECT 1 FROM DEVICES WHERE ID_DEVICE = %s", (b.device,))
            if not cur.fetchone():
                continue  # FK to DEVICES: only registered devices
            cur.execute(
                """INSERT INTO DEVICE_BASELINE
                       (ID_DEVICE, MODEL_NAME, RUN_ID, STEPS_PER_SEC, CPU_PSI, MEM_PSI, TEMP_MAX, ROUNDS)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (b.device, model_name, run_id, b.steps_per_sec, b.cpu_psi, b.mem_psi,
                 b.temp_max, b.rounds),
            )


def load_baselines(conn, model_name: str, devices: Iterable[str]) -> Dict[str, Baseline]:
    """Latest saved baseline of each device for this model (to reuse without calibrating)."""
    out: Dict[str, Baseline] = {}
    with conn.cursor() as cur:
        for device in devices:
            cur.execute(
                """SELECT STEPS_PER_SEC, CPU_PSI, MEM_PSI, TEMP_MAX, ROUNDS FROM DEVICE_BASELINE
                   WHERE ID_DEVICE = %s AND MODEL_NAME = %s
                   ORDER BY MEASURED_AT_UTC DESC LIMIT 1""",
                (device, model_name),
            )
            row = cur.fetchone()
            if row:
                out[device] = Baseline(device, float(row[0]),
                                       None if row[1] is None else float(row[1]),
                                       None if row[2] is None else float(row[2]),
                                       None if row[3] is None else float(row[3]), int(row[4]))
    return out


def load_hw_classes(conn, devices: Iterable[str]) -> Dict[str, str]:
    """DEVICES.HW_CLASS of each device ('pi4', 'pi3b', 'pi3bplus'...); missing = no entry."""
    out: Dict[str, str] = {}
    with conn.cursor() as cur:
        for device in devices:
            cur.execute("SELECT HW_CLASS FROM DEVICES WHERE ID_DEVICE = %s", (device,))
            row = cur.fetchone()
            if row and row[0]:
                out[device] = str(row[0])
    return out
