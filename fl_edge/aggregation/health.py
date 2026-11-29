"""Fórmula de salud del hardware y peso de agregación (Python puro, sin Flower ni BD).

Para cada nodo k en una ronda:

    EFECTO   e_k = 1 - min(1, pasos_hechos / pasos_esperados_k)       (déficit de trabajo)
    CAUSAS   c_k contención de CPU   (PSI cpu, % de tiempo esperando CPU)
             f_k pérdida de frecuencia = 1 - frec_actual / frec_max   (throttling)
             m_k presión de memoria  (PSI memory)
             θ_k temperatura         (precursor del throttling)

v3 — capacidad frente a estado. Con línea base del dispositivo (ronda de calibración,
ver fl_edge/aggregation/baseline.py):
    pasos_esperados_k = min(pasos_planificados, r_k⁰ · duración_k)
        r_k⁰ = pasos/segundo del propio dispositivo en estado normal. Un equipo lento
        pero sano tiene e_k ≈ 0: su capacidad no se castiga, solo su degradación.
    c_k, m_k = exceso de PSI sobre la base del dispositivo (no el valor absoluto)
    θ_k      = rango térmico de su clase de hardware (la Pi 3 B+ limita desde 60 °C)
Sin línea base (nodo nuevo o sin calibrar) se usa la fórmula anterior (absoluta).

Telemetría faltante (paso 3): si no hay ninguna señal de hardware en la ventana ni en los
últimos `max_age` segundos, el bloque de causas vale `missing_hw_stress` (p. ej. 0,5,
penalización leve) en lugar de excluirse. Así no reportar nunca sale mejor que reportar un
estado degradado. missing_hw_stress = None conserva la regla anterior (neutral).

    H_k = Σ w_i·x_i / Σ w_i      sobre las señales de hardware DISPONIBLES
    s_k = α·e_k + (1-α)·H_k       (variante 'combined')
        = e_k                     (variante 'work': solo efecto)
        = H_k                     (variante 'hw':   solo causas)
    h_k = exp(-λ·s_k)             salud ∈ [e^-λ, 1]
    ω_k = n_k · h_k^γ             γ = 0  ⇒  FedAvg exacto

Cada señal se normaliza a [0, 1] con un rango de referencia fijo (no min-max entre
nodos: con 2–4 nodos exageraría diferencias mínimas). Los rangos se calibran en el
piloto con línea base sin carga y con carga máxima.

Señal ausente -> se excluye y se renormalizan los pesos de las restantes.
Sin ninguna señal de hardware -> se marca `missing_hw` y el bloque de causas se
excluye (en 'combined', s_k = e_k; en 'hw', s_k = 0, es decir, neutral).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

VARIANTS = ("combined", "work", "hw")


@dataclass
class HealthConfig:
    variant: str = "combined"
    gamma: float = 0.0
    lam: float = 2.0
    alpha: float = 0.5  # peso del EFECTO frente a las CAUSAS (combined)
    # Pesos de las causas (se renormalizan sobre las disponibles)
    w_cpu: float = 0.35
    w_freq: float = 0.35
    w_mem: float = 0.20
    w_temp: float = 0.10
    # Rangos de normalización [lo, hi] -> [0, 1]
    cpu_psi_range: Tuple[float, float] = (5.0, 60.0)    # % tiempo esperando CPU
    load_range: Tuple[float, float] = (1.0, 3.0)        # respaldo: load1 / núcleos
    mem_psi_range: Tuple[float, float] = (0.0, 20.0)    # % tiempo esperando memoria
    ram_range: Tuple[float, float] = (70.0, 95.0)       # respaldo: % RAM usada
    temp_range: Tuple[float, float] = (70.0, 85.0)      # °C (Pi 4 limita entre 80 y 85)
    # v3: exceso de PSI sobre la línea base del dispositivo -> [0, 1]
    cpu_psi_excess_range: Tuple[float, float] = (0.0, 50.0)
    mem_psi_excess_range: Tuple[float, float] = (0.0, 20.0)
    # Paso 3: H_k de un nodo sin ninguna telemetría de hardware (None = neutral, se excluye)
    missing_hw_stress: Optional[float] = 0.5

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"variante desconocida '{self.variant}'; use una de {VARIANTS}")
        if self.lam < 0 or self.gamma < 0 or not 0.0 <= self.alpha <= 1.0:
            raise ValueError("se requiere lam >= 0, gamma >= 0 y 0 <= alpha <= 1")
        if self.missing_hw_stress is not None and not 0.0 <= self.missing_hw_stress <= 1.0:
            raise ValueError("missing_hw_stress debe estar entre 0 y 1 (o ser None)")


@dataclass
class NodeInput:
    """Lo que el servidor sabe de un nodo en la ronda."""
    num_examples: float
    steps_done: Optional[float] = None
    steps_planned: Optional[float] = None
    # Telemetría cruda de la ventana (None = no disponible)
    cpu_psi: Optional[float] = None
    load_per_core: Optional[float] = None
    mem_psi: Optional[float] = None
    ram_pct: Optional[float] = None
    freq_ratio: Optional[float] = None
    temp_max: Optional[float] = None
    # v3: duración del entrenamiento local y línea base del dispositivo (None = sin base)
    train_seconds: Optional[float] = None
    base_rate: Optional[float] = None          # r_k⁰, pasos por segundo en estado normal
    base_cpu_psi: Optional[float] = None
    base_mem_psi: Optional[float] = None
    temp_range: Optional[Tuple[float, float]] = None  # rango térmico de su clase de hardware


@dataclass
class NodeHealth:
    work: float                      # e_k
    cpu: Optional[float]             # c_k
    freq: Optional[float]            # f_k
    mem: Optional[float]             # m_k
    temp: Optional[float]            # θ_k
    hw: float                        # H_k
    stress: float                    # s_k
    health: float                    # h_k
    weight: float                    # ω_k (sin normalizar)
    weight_share: float = 0.0        # ω_k / Σ ω_j
    missing_hw: bool = False
    sources: Dict[str, str] = field(default_factory=dict)  # qué señal se usó (psi/load, ...)
    expected_steps: Optional[float] = None    # pasos esperados (v3) o planificados


def normalize(x: float, lo: float, hi: float) -> float:
    """Lineal a [0, 1], saturando fuera del rango."""
    if hi <= lo:
        raise ValueError(f"rango inválido [{lo}, {hi}]")
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def expected_steps(planned: Optional[float], base_rate: Optional[float],
                   train_seconds: Optional[float]) -> Optional[float]:
    """Pasos que el dispositivo debió hacer en su ventana, según su propia línea base.

    Sin línea base o sin duración: los planificados (fórmula anterior).
    """
    if planned is None:
        return None
    if base_rate is None or train_seconds is None or base_rate <= 0 or train_seconds <= 0:
        return planned
    return min(planned, base_rate * train_seconds)


def work_deficit(done: Optional[float], expected: Optional[float]) -> float:
    if done is None or expected is None or expected <= 0:
        return 0.0  # sin información de trabajo: neutral
    return 1.0 - min(1.0, max(0.0, done / expected))


def node_health(node: NodeInput, cfg: HealthConfig) -> NodeHealth:
    sources: Dict[str, str] = {}

    expected = expected_steps(node.steps_planned, node.base_rate, node.train_seconds)
    e = work_deficit(node.steps_done, expected)
    if expected is not None and node.steps_planned is not None and expected != node.steps_planned:
        sources["work"] = "baseline"

    c = None
    if node.cpu_psi is not None and node.base_cpu_psi is not None:
        excess = max(0.0, node.cpu_psi - node.base_cpu_psi)
        c, sources["cpu"] = normalize(excess, *cfg.cpu_psi_excess_range), "psi-excess"
    elif node.cpu_psi is not None:
        c, sources["cpu"] = normalize(node.cpu_psi, *cfg.cpu_psi_range), "psi"
    elif node.load_per_core is not None:
        c, sources["cpu"] = normalize(node.load_per_core, *cfg.load_range), "load"

    f = None
    if node.freq_ratio is not None:
        f, sources["freq"] = min(1.0, max(0.0, 1.0 - node.freq_ratio)), "cpufreq"

    m = None
    if node.mem_psi is not None and node.base_mem_psi is not None:
        excess = max(0.0, node.mem_psi - node.base_mem_psi)
        m, sources["mem"] = normalize(excess, *cfg.mem_psi_excess_range), "psi-excess"
    elif node.mem_psi is not None:
        m, sources["mem"] = normalize(node.mem_psi, *cfg.mem_psi_range), "psi"
    elif node.ram_pct is not None:
        m, sources["mem"] = normalize(node.ram_pct, *cfg.ram_range), "ram"

    t = None
    if node.temp_max is not None:
        t_range = node.temp_range or cfg.temp_range
        t, sources["temp"] = normalize(node.temp_max, *t_range), "sensor"

    pairs = [(x, w) for x, w in ((c, cfg.w_cpu), (f, cfg.w_freq), (m, cfg.w_mem), (t, cfg.w_temp))
             if x is not None and w > 0]
    total_w = sum(w for _, w in pairs)
    hw = sum(x * w for x, w in pairs) / total_w if total_w > 0 else 0.0
    missing_hw = total_w == 0
    # Paso 3: without any hardware telemetry the cause block gets a mild penalty
    # (missing_hw_stress) instead of counting as healthy. None keeps the old rule.
    penalize_missing = missing_hw and cfg.missing_hw_stress is not None
    if penalize_missing:
        hw = cfg.missing_hw_stress
        sources["hw"] = "missing-penalty"

    if cfg.variant == "work":
        s = e
    elif cfg.variant == "hw":
        s = hw
    elif missing_hw and not penalize_missing:
        # Old rule: the absent block is excluded. If it counted as 0, missing
        # telemetry would halve the work-deficit penalty.
        s = e
    else:
        s = cfg.alpha * e + (1.0 - cfg.alpha) * hw

    h = math.exp(-cfg.lam * s)
    w = float(node.num_examples) * (h ** cfg.gamma)
    return NodeHealth(e, c, f, m, t, hw, s, h, w, missing_hw=missing_hw, sources=sources,
                      expected_steps=expected)


def compute_weights(nodes: List[NodeInput], cfg: HealthConfig) -> List[NodeHealth]:
    """Salud y peso de cada nodo de la ronda; completa la participación normalizada."""
    out = [node_health(n, cfg) for n in nodes]
    total = sum(r.weight for r in out)
    for r in out:
        r.weight_share = r.weight / total if total > 0 else 0.0
    return out
