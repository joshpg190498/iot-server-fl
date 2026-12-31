"""Analysis of the experimental campaign (step A6): figures, tables and statistics.

    uv run python -m fl_edge.analysis experiments/campaign.yaml
    uv run python -m fl_edge.analysis experiments/campaign.yaml --out results/tesis-v1/report

Reads the COMPLETED runs of the campaign from Postgres (RUN_FL, ROUND_FL, UPDATES_FL,
WORKLOAD) and writes to results/<campaign>/report/:
  fig_*.pdf / fig_*.png   figures (PDF is vector, for LaTeX)
  tab_*.tex / tab_*.csv   tables (booktabs)
  stats.json              every number of the report
  README.md               what was produced, what was skipped and why
It can run at any time: with few runs it draws what it can and says what is missing.

Statistics (pre-registered in claude/hipotesis-y-plan-v2.md):
  - paired by seed (every strategy of a seed saw the same data, start and workload);
  - exact two-sided Wilcoxon signed-rank; effect size = rank-biserial correlation and
    the median of the paired differences with a 95 % bootstrap interval;
  - ONE confirmatory test: telemetry_weighted vs fedavg on final accuracy (no
    correction). Every other comparison is exploratory and reported with Holm.
  - final accuracy = mean of the last 3 rounds; a run that never reaches the target
    counts as (rounds + 1) for "rounds to target" (conservative), and is reported.
The workload label (peak/base) is ground truth only: the health formula never sees it.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Fixed colour per strategy (entity, never rank). Validated default categorical slots
# 1-7 (dataviz reference palette, light surface).
STRATEGY_COLORS = {
    "fedavg": "#257de0", "telemetry_weighted": "#f47230", "fedprox": "#00b894",
    "fednova": "#f2a600", "fednova_health": "#ee7fac", "telemetry_work": "#008a17",
    "telemetry_hw": "#6a4ce2",
}
STRATEGY_LABELS = {
    "fedavg": "FedAvg", "telemetry_weighted": "Propuesta (telemetría)", "fedprox": "FedProx",
    "fednova": "FedNova", "fednova_health": "FedNova + salud", "telemetry_work": "Solo trabajo",
    "telemetry_hw": "Solo hardware",
}
MAIN_ORDER = ["fedavg", "fedprox", "fednova", "fednova_health", "telemetry_weighted"]
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONFIRMATORY = ("telemetry_weighted", "fedavg", "final_acc")
SIGNALS = [("stress", "s_k (combinado)"), ("sig_work", "trabajo e_k"), ("sig_cpu", "CPU c_k"),
           ("sig_freq", "frecuencia f_k"), ("sig_mem", "memoria m_k"), ("sig_temp", "temperatura θ_k")]


# ===================================================================== loading

def _f(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load(campaign: str, conn=None) -> Dict[str, Any]:
    """Completed runs of the campaign (latest per block/strategy/seed) and their rows."""
    import psycopg
    from psycopg.rows import dict_row

    from fl_edge.registry.models import db_url_from_env

    own = conn is None
    conn = conn or psycopg.connect(db_url_from_env(), connect_timeout=5)
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""SELECT RUN_ID, BLOCK, STRATEGY, SEED, STARTED_AT_UTC, ENDED_AT_UTC,
                                  TARGET_ACCURACY, DATASET
                           FROM RUN_FL WHERE CAMPAIGN = %s AND STATUS = 'completed'
                           ORDER BY STARTED_AT_UTC""", (campaign,))
            latest = {}
            for r in cur.fetchall():
                latest[(r["block"], r["strategy"], r["seed"])] = r
            runs = list(latest.values())
            ids = [r["run_id"] for r in runs]
            rounds, updates, workload = defaultdict(list), defaultdict(list), []
            if ids:
                cur.execute("""SELECT RUN_ID, ROUND_NUMBER, CENTRAL_ACCURACY, CENTRAL_LOSS,
                                      ROUND_DURATION_S, TELEMETRY_QUERY_MS, HEALTH_MS,
                                      AGGREGATION_MS, LOO_MS, CALIBRATION
                               FROM ROUND_FL WHERE RUN_ID = ANY(%s) ORDER BY ROUND_NUMBER""", (ids,))
                for r in cur.fetchall():
                    rounds[r["run_id"]].append({k: _f(v) if k != "run_id" else v for k, v in r.items()})
                cur.execute("""SELECT r.RUN_ID, r.ROUND_NUMBER, u.DEVICE_LABEL, u.NUM_EXAMPLES,
                                      u.STEPS_DONE, u.EXPECTED_STEPS, u.TIME_BUDGET_S_USED,
                                      u.CPU_PSI, u.MEM_PSI, u.FREQ_RATIO, u.TEMP_MAX,
                                      u.SIG_WORK, u.SIG_CPU, u.SIG_FREQ, u.SIG_MEM, u.SIG_TEMP,
                                      u.STRESS, u.HEALTH_WEIGHT, u.AGGREGATION_WEIGHT, u.CALIBRATION,
                                      u.LOO_DELTA_LOSS, u.LOO_DELTA_ACC, u.COSINE_TO_AGG,
                                      u.CLASS_COUNTS, u.CLIENT_SETUP_S, u.STRESS_PROFILE,
                                      u.WORKLOAD_TARGET_PCT, u.WORKLOAD_PEAK_FRAC,
                                      u.TRAIN_STARTED_UTC, u.TRAIN_ENDED_UTC
                               FROM UPDATES_FL u JOIN ROUND_FL r ON r.ID = u.ID_ROUND_FL
                               WHERE r.RUN_ID = ANY(%s)""", (ids,))
                for r in cur.fetchall():
                    row = {k: (v if k in ("run_id", "device_label", "class_counts", "stress_profile",
                                          "train_started_utc", "train_ended_utc", "calibration")
                               else _f(v)) for k, v in r.items()}
                    updates[r["run_id"]].append(row)
                cur.execute("SELECT to_regclass('public.workload')")
                if cur.fetchone()["to_regclass"] is not None:
                    t0 = min(r["started_at_utc"] for r in runs)
                    t1 = max(r["ended_at_utc"] or r["started_at_utc"] for r in runs)
                    cur.execute("""SELECT ID_DEVICE, PHASE, TARGET_PCT, CPU_PCT, LATENCY_P95_MS,
                                          COLLECTED_AT_UTC FROM WORKLOAD
                                   WHERE COLLECTED_AT_UTC BETWEEN %s AND %s""", (t0, t1))
                    workload = [{k: _f(v) if k in ("target_pct", "cpu_pct", "latency_p95_ms") else v
                                 for k, v in r.items()} for r in cur.fetchall()]
        return {"campaign": campaign, "runs": runs, "rounds": dict(rounds),
                "updates": dict(updates), "workload": workload}
    finally:
        if own:
            conn.close()


# ===================================================================== metrics

def run_metrics(rounds: List[Dict[str, Any]], target: float) -> Dict[str, Any]:
    rs = sorted([r for r in rounds if (r.get("round_number") or 0) >= 1 and r.get("central_accuracy") is not None],
                key=lambda r: r["round_number"])
    if not rs:
        return {}
    acc = [r["central_accuracy"] for r in rs]
    dur = [r.get("round_duration_s") or 0.0 for r in rs]
    elapsed = np.cumsum(dur) / 60.0
    hit = next((i for i, a in enumerate(acc) if a >= target), None)
    n = len(rs)
    return {
        "rounds": [int(r["round_number"]) for r in rs], "acc": acc, "elapsed_min": elapsed.tolist(),
        "final_acc": float(np.mean(acc[-3:])),
        "reached": hit is not None,
        "rounds_to_target": (hit + 1) if hit is not None else n + 1,
        "minutes_to_target": float(elapsed[hit]) if hit is not None else float(elapsed[-1]),
        "total_min": float(elapsed[-1]),
    }


def per_block(data: Dict[str, Any]) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    """block -> strategy -> seed -> metrics (+ run_id)."""
    out: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for run in data["runs"]:
        target = float(run.get("target_accuracy") or 0.85)
        m = run_metrics(data["rounds"].get(run["run_id"], []), target)
        if m:
            m["run_id"] = run["run_id"]
            out[run["block"]][run["strategy"]][int(run["seed"])] = m
    return out


# ================================================================== statistics

def holm(pvalues: List[Optional[float]]) -> List[Optional[float]]:
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    order = sorted(idx, key=lambda i: pvalues[i])
    adj: List[Optional[float]] = [None] * len(pvalues)
    running = 0.0
    m = len(order)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def paired_test(a: Dict[int, float], b: Dict[int, float], seed: int = 2026) -> Dict[str, Any]:
    """a vs b paired by seed: Wilcoxon exact, rank-biserial, bootstrap CI of the median diff."""
    from scipy.stats import rankdata, wilcoxon

    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds], dtype=float)
    res: Dict[str, Any] = {"n": len(seeds), "seeds": seeds,
                           "mean_a": float(np.mean([a[s] for s in seeds])) if seeds else None,
                           "mean_b": float(np.mean([b[s] for s in seeds])) if seeds else None,
                           "median_diff": float(np.median(d)) if len(d) else None,
                           "p": None, "rank_biserial": None, "ci95": None}
    if len(d) == 0:
        return res
    nz = d[d != 0]
    if len(nz):
        ranks = rankdata(np.abs(nz))
        wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        res["rank_biserial"] = float((wp - wm) / (wp + wm))
    if len(d) >= 2 and len(nz) >= 1:
        try:
            res["p"] = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided",
                                      method="exact" if len(nz) == len(d) else "auto").pvalue)
        except ValueError:
            res["p"] = None
    rng = np.random.default_rng(seed)
    boots = [np.median(rng.choice(d, size=len(d), replace=True)) for _ in range(4000)]
    res["ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return res


def auc_mw(pos: List[float], neg: List[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    from scipy.stats import mannwhitneyu

    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def roc_points(pos: List[float], neg: List[float]) -> Tuple[List[float], List[float]]:
    thr = sorted(set(pos) | set(neg), reverse=True)
    fpr, tpr = [0.0], [0.0]
    for t in thr:
        tpr.append(sum(p >= t for p in pos) / len(pos))
        fpr.append(sum(n >= t for n in neg) / len(neg))
    return fpr, tpr


# ===================================================================== figures

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
        "figure.dpi": 100, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    return plt


class Report:
    def __init__(self, data: Dict[str, Any], out: Path):
        self.data, self.out = data, out
        out.mkdir(parents=True, exist_ok=True)
        self.blocks = per_block(data)
        self.stats: Dict[str, Any] = {"campaign": data["campaign"], "runs": len(data["runs"])}
        self.made: List[Tuple[str, str]] = []
        self.skipped: List[Tuple[str, str]] = []
        self.plt = _plt()

    # ---- helpers
    def save(self, fig, name: str, title: str) -> None:
        for ext in ("pdf", "png"):
            fig.savefig(self.out / f"{name}.{ext}", dpi=200 if ext == "png" else None)
        self.plt.close(fig)
        self.made.append((name, title))

    def skip(self, name: str, why: str) -> None:
        self.skipped.append((name, why))

    def updates(self, blocks=("main", "ablation"), calibration=False) -> List[Dict[str, Any]]:
        ids = {r["run_id"]: r for r in self.data["runs"] if r["block"] in blocks}
        rows = []
        for rid, run in ids.items():
            for u in self.data["updates"].get(rid, []):
                if not calibration and u.get("calibration"):
                    continue
                rows.append({**u, "strategy": run["strategy"], "seed": run["seed"], "block": run["block"]})
        return rows

    def representative(self, strategy="telemetry_weighted", block="main") -> Optional[str]:
        runs = self.blocks.get(block, {}).get(strategy, {})
        return runs[min(runs)]["run_id"] if runs else None

    # ---- 1. accuracy vs round and vs time
    def fig_accuracy(self, block="main", name="fig01_precision"):
        strat = self.blocks.get(block, {})
        if not strat:
            return self.skip(name, f"sin corridas completas del bloque {block}")
        from scipy.stats import t as tdist

        plt = self.plt
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
        for s in dict.fromkeys(x for x in MAIN_ORDER + list(STRATEGY_COLORS) if x in strat):
            runs = list(strat[s].values())
            n_r = min(len(m["acc"]) for m in runs)
            acc = np.array([m["acc"][:n_r] for m in runs])
            el = np.array([m["elapsed_min"][:n_r] for m in runs])
            x = np.arange(1, n_r + 1)
            mean = acc.mean(axis=0)
            col = STRATEGY_COLORS.get(s, TEXT2)
            axes[0].plot(x, mean, color=col, label=STRATEGY_LABELS.get(s, s))
            axes[1].plot(el.mean(axis=0), mean, color=col)
            if len(runs) > 1:
                half = tdist.ppf(0.975, len(runs) - 1) * acc.std(axis=0, ddof=1) / math.sqrt(len(runs))
                axes[0].fill_between(x, mean - half, mean + half, color=col, alpha=0.15, linewidth=0)
        axes[0].set(xlabel="Ronda", ylabel="Precisión de test", title="Por ronda (media ± IC 95 %)")
        axes[1].set(xlabel="Tiempo de reloj (min)", title="Por tiempo (media)")
        axes[0].legend(frameon=False, loc="lower right")
        self.save(fig, name, f"Precisión vs ronda y vs tiempo ({block})")

    # ---- 2/3. paired dot plots
    def fig_paired(self, metric: str, ylabel: str, name: str, title: str, block="main", order=None):
        strat = self.blocks.get(block, {})
        order = [s for s in (order or MAIN_ORDER) if s in strat]
        if len(order) < 2:
            return self.skip(name, f"faltan estrategias del bloque {block}")
        plt = self.plt
        fig, ax = plt.subplots(figsize=(max(3.2, 1.05 * len(order) + 1), 2.8))
        seeds = sorted({sd for s in order for sd in strat[s]})
        for sd in seeds:                              # one recessive line per seed
            pts = [(i, strat[s][sd][metric]) for i, s in enumerate(order) if sd in strat[s]]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=GRID, linewidth=1, zorder=1)
        for i, s in enumerate(order):
            vals = [m[metric] for m in strat[s].values()]
            ax.scatter([i] * len(vals), vals, s=28, color=STRATEGY_COLORS.get(s, TEXT2),
                       edgecolor="white", linewidth=1.2, zorder=3)
            ax.plot([i - 0.22, i + 0.22], [np.median(vals)] * 2, color=TEXT, linewidth=1.6, zorder=4)
        ax.set_xticks(range(len(order)), [STRATEGY_LABELS.get(s, s) for s in order], rotation=20, ha="right")
        ax.set(ylabel=ylabel, title=title)
        ax.grid(axis="x", visible=False)
        self.save(fig, name, title)

    # ---- 4. weight heatmap
    def fig_weights(self, name="fig04_pesos"):
        rid = self.representative()
        if not rid:
            return self.skip(name, "sin corrida de la propuesta en el bloque main")
        ups = self.data["updates"].get(rid, [])
        devices = sorted({u["device_label"] for u in ups})
        rounds = sorted({int(u["round_number"]) for u in ups})
        M = np.full((len(devices), len(rounds)), np.nan)
        peaks = []
        for u in ups:
            i, j = devices.index(u["device_label"]), rounds.index(int(u["round_number"]))
            M[i, j] = 100 * (u.get("aggregation_weight") or 0)
            if u.get("stress_profile") in ("peak", "mixed"):
                peaks.append((i, j, u["stress_profile"]))
        plt = self.plt
        fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(devices) + 1.2))
        im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0)
        for i, j, kind in peaks:
            ax.add_patch(self.plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                            edgecolor="#f47230", linewidth=1.8 if kind == "peak" else 1.0,
                                            linestyle="-" if kind == "peak" else "--"))
        ax.set_yticks(range(len(devices)), devices)
        ax.set_xticks(range(len(rounds)), rounds)
        ax.set(xlabel="Ronda", title="Peso de agregación por nodo (%) — recuadro: ronda con pico de carga")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).set_label("peso %")
        self.save(fig, name, "Peso ω_k por nodo y ronda con los picos marcados")

    # ---- 5. telemetry per round of one device
    def fig_telemetry(self, name="fig05_telemetria"):
        rid = self.representative()
        ups = self.data["updates"].get(rid or "", [])
        devs = [d for d in ("NODE001", "NODE003") if any(u["device_label"] == d for u in ups)]
        if not devs:
            return self.skip(name, "sin corrida representativa con NODE001/NODE003")
        dev = devs[0]
        rows = sorted([u for u in ups if u["device_label"] == dev], key=lambda u: u["round_number"])
        x = [int(u["round_number"]) for u in rows]
        panels = [("cpu_psi", "cpuPSI (%)"), ("freq_ratio", "frecuencia / máx"), ("temp_max", "temp. (°C)"),
                  ("workload_target_pct", "demanda carga (%)"), ("health_weight", "salud h_k")]
        plt = self.plt
        fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 6.2), sharex=True)
        for ax, (key, lab) in zip(axes, panels):
            ax.plot(x, [u.get(key) for u in rows], color="#257de0", marker="o", markersize=3)
            ax.set_ylabel(lab)
            for u in rows:
                if u.get("stress_profile") == "peak":
                    ax.axvspan(u["round_number"] - 0.5, u["round_number"] + 0.5, color="#f47230", alpha=0.12, lw=0)
        axes[0].set_title(f"{dev}: señales por ronda (sombreado: ronda con pico de carga)")
        axes[-1].set_xlabel("Ronda")
        self.save(fig, name, f"Telemetría y salud por ronda de {dev}")

    # ---- 6. ROC of the health indicator detecting peaks (H4)
    def fig_roc(self, name="fig06_roc"):
        rows = [u for u in self.updates() if u.get("stress_profile") in ("peak", "base")]
        pos = [u for u in rows if u["stress_profile"] == "peak"]
        neg = [u for u in rows if u["stress_profile"] == "base"]
        if len(pos) < 3 or len(neg) < 3:
            return self.skip(name, f"pocas rondas etiquetadas (pico {len(pos)}, base {len(neg)})")
        plt = self.plt
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        res = {}
        rng = np.random.default_rng(7)
        for (key, lab), col in zip(SIGNALS, ["#f47230", "#257de0", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]):
            p = [u[key] for u in pos if u.get(key) is not None]
            n = [u[key] for u in neg if u.get(key) is not None]
            auc = auc_mw(p, n)
            if auc is None:
                continue
            boots = [auc_mw(list(rng.choice(p, len(p))), list(rng.choice(n, len(n)))) for _ in range(500)]
            res[key] = {"auc": auc, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                        "n_peak": len(p), "n_base": len(n)}
            fpr, tpr = roc_points(p, n)
            ax.plot(fpr, tpr, color=col, linewidth=2.2 if key == "stress" else 1.2,
                    label=f"{lab}  AUC {auc:.2f}")
        ax.plot([0, 1], [0, 1], color=GRID, linestyle="--", linewidth=1)
        ax.set(xlabel="Falsos positivos", ylabel="Verdaderos positivos", title="¿Detecta la telemetría el pico?")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        self.stats["h4_detection"] = res
        self.save(fig, name, "ROC: s_k y cada señal detectando las rondas con pico de carga")

    # ---- 7. stress vs leave-one-out contribution (H4)
    def fig_loo(self, name="fig07_loo"):
        from scipy.stats import spearmanr

        rows = [u for u in self.updates() if u.get("loo_delta_loss") is not None and u.get("stress") is not None]
        if len(rows) < 8:
            return self.skip(name, f"pocas actualizaciones con leave-one-out ({len(rows)})")
        res = {}
        for key, _ in SIGNALS:
            pairs = [(u[key], u["loo_delta_loss"]) for u in rows if u.get(key) is not None]
            if len(pairs) >= 8 and len({p[0] for p in pairs}) > 1:
                rho, p = spearmanr([a for a, _ in pairs], [b for _, b in pairs])
                res[key] = {"rho": float(rho), "p": float(p), "n": len(pairs)}
        self.stats["h4_loo_spearman"] = res
        plt = self.plt
        fig, ax = plt.subplots(figsize=(3.8, 3.0))
        for dev, col in zip(sorted({u["device_label"] for u in rows}), ["#257de0", "#f47230", "#00b894", "#6a4ce2"]):
            d = [u for u in rows if u["device_label"] == dev]
            ax.scatter([u["stress"] for u in d], [u["loo_delta_loss"] for u in d], s=12, color=col,
                       alpha=0.7, edgecolor="none", label=dev)
        ax.axhline(0, color=TEXT2, linewidth=0.8)
        rho = res.get("stress", {}).get("rho")
        ax.set(xlabel="Estrés s_k", ylabel="Aporte leave-one-out (Δ pérdida)",
               title=f"Estrés vs aporte (Spearman ρ = {rho:.2f})" if rho is not None else "Estrés vs aporte")
        ax.legend(frameon=False, fontsize=7)
        self.save(fig, name, "Estrés vs aporte leave-one-out de cada actualización")

    # ---- 9. overhead (H5)
    def fig_overhead(self, name="fig09_sobrecarga"):
        rows = []
        for run in self.data["runs"]:
            for r in self.data["rounds"].get(run["run_id"], []):
                if r.get("round_duration_s"):
                    ms = sum((r.get(k) or 0) for k in ("telemetry_query_ms", "health_ms", "aggregation_ms"))
                    rows.append((run["strategy"], 100 * ms / 1000 / r["round_duration_s"], ms))
        if not rows:
            return self.skip(name, "sin duraciones de ronda")
        by = defaultdict(list)
        for s, pct, _ in rows:
            by[s].append(pct)
        self.stats["h5_overhead_pct"] = {s: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                                             "max": float(np.max(v)), "n_rounds": len(v)} for s, v in by.items()}
        order = [s for s in MAIN_ORDER + ["telemetry_work", "telemetry_hw"] if s in by]
        plt = self.plt
        fig, ax = plt.subplots(figsize=(5.0, 2.6))
        ax.boxplot([by[s] for s in order], showfliers=False, widths=0.5,
                   medianprops={"color": TEXT}, boxprops={"color": TEXT2}, whiskerprops={"color": TEXT2},
                   capprops={"color": TEXT2})
        ax.set_xticks(range(1, len(order) + 1), [STRATEGY_LABELS.get(s, s) for s in order], rotation=20, ha="right")
        ax.axhline(5, color="#dc3c3d", linestyle="--", linewidth=1)
        ax.text(len(order) + 0.4, 5, "límite H5: 5 %", color=TEXT2, va="bottom", ha="right", fontsize=7)
        ax.set(ylabel="% de la ronda", title="Sobrecarga: telemetría + fórmula + agregación")
        ax.grid(axis="x", visible=False)
        self.save(fig, name, "Sobrecarga del método respecto de la duración de la ronda (H5)")

    # ---- 10. baseline and client setup per device
    def fig_hardware(self, name="fig10_hardware"):
        rows = self.updates(blocks=("main",))
        r0, setup = defaultdict(list), defaultdict(list)
        for u in rows:
            if u.get("expected_steps") and u.get("time_budget_s_used"):
                r0[u["device_label"]].append(u["expected_steps"] / u["time_budget_s_used"])
            if u.get("client_setup_s") is not None:
                setup[u["device_label"]].append(u["client_setup_s"])
        devs = sorted(set(r0) | set(setup))
        if not devs:
            return self.skip(name, "sin línea base registrada")
        self.stats["hardware"] = {d: {"baseline_steps_per_s": float(np.median(r0[d])) if r0[d] else None,
                                      "client_setup_s": float(np.median(setup[d])) if setup[d] else None}
                                  for d in devs}
        plt = self.plt
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
        for ax, src, lab in ((axes[0], r0, "pasos/s (línea base r_k⁰)"), (axes[1], setup, "arranque del cliente (s)")):
            vals = [float(np.median(src[d])) if src[d] else 0 for d in devs]
            ax.barh(devs, vals, color="#257de0", height=0.5)
            for i, v in enumerate(vals):
                ax.text(v, i, f" {v:.0f}", va="center", color=TEXT, fontsize=8)
            ax.set(xlabel=lab)
            ax.grid(axis="y", visible=False)
        self.save(fig, name, "Capacidad base y arranque del cliente por equipo")

    # ---- 11. class distribution (non-IID)
    def fig_classes(self, name="fig11_clases"):
        per_seed = {}
        for run in self.data["runs"]:
            if run["block"] != "main" or run["seed"] in per_seed:
                continue
            ups = [u for u in self.data["updates"].get(run["run_id"], []) if int(u["round_number"]) == 1]
            counts = {}
            for u in ups:
                c = u.get("class_counts")
                c = json.loads(c) if isinstance(c, str) else c
                if c:
                    counts[u["device_label"]] = [float(v) for v in (c.values() if isinstance(c, dict) else c)]
            if counts:
                per_seed[run["seed"]] = counts
        if not per_seed:
            return self.skip(name, "sin conteos de clases")
        seeds = sorted(per_seed)[:3]
        plt = self.plt
        fig, axes = plt.subplots(1, len(seeds), figsize=(2.5 * len(seeds) + 0.8, 2.2), sharey=True, squeeze=False)
        classes = ["caminar", "subir", "bajar", "sentado", "de pie", "acostado"]
        for ax, sd in zip(axes[0], seeds):
            devs = sorted(per_seed[sd])
            left = np.zeros(len(devs))
            for k in range(6):
                vals = np.array([per_seed[sd][d][k] / max(sum(per_seed[sd][d]), 1) for d in devs])
                ax.barh(devs, vals, left=left, color=CLASS_COLORS[k], height=0.55, edgecolor="white", linewidth=1,
                        label=classes[k])
                left += vals
            ax.set(title=f"Semilla {sd}", xlabel="proporción")
            ax.grid(False)
        axes[0][-1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        self.save(fig, name, "Distribución de clases por nodo (Dirichlet α = 0,5)")

    # ---- 12. inference latency during training (impact on the device's application)
    def fig_latency(self, name="fig12_latencia"):
        wl = [w for w in self.data.get("workload", []) if w.get("phase") == "base" and w.get("latency_p95_ms")]
        if not wl:
            return self.skip(name, "sin datos de la carga experimental en la ventana de la campaña")
        windows = defaultdict(list)
        for ups in self.data["updates"].values():
            for u in ups:
                if u.get("train_started_utc") and u.get("train_ended_utc"):
                    windows[u["device_label"]].append((u["train_started_utc"], u["train_ended_utc"]))
        res, groups = {}, []
        for dev in sorted({w["id_device"] for w in wl}):
            ws = sorted(windows.get(dev, []))
            starts = [a for a, _ in ws]
            inside, outside = [], []
            for w in wl:
                if w["id_device"] != dev:
                    continue
                i = bisect.bisect_right(starts, w["collected_at_utc"]) - 1
                (inside if i >= 0 and w["collected_at_utc"] <= ws[i][1] else outside).append(w["latency_p95_ms"])
            if inside and outside:
                res[dev] = {"median_training_ms": float(np.median(inside)), "median_idle_ms": float(np.median(outside)),
                            "ratio": float(np.median(inside) / np.median(outside)), "n_training": len(inside),
                            "n_idle": len(outside)}
                groups.append((dev, outside, inside))
        if not groups:
            return self.skip(name, "no hay muestras dentro y fuera del entrenamiento")
        self.stats["inference_latency"] = res
        plt = self.plt
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        data, labels = [], []
        for dev, out, ins in groups:
            data += [out, ins]
            labels += [f"{dev}\nsin FL", f"{dev}\ncon FL"]
        ax.boxplot(data, showfliers=False, widths=0.5, medianprops={"color": TEXT})
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
        ax.set(ylabel="latencia p95 por lote (ms)", title="Latencia de la inferencia (demanda base)")
        ax.grid(axis="x", visible=False)
        self.save(fig, name, "Efecto del entrenamiento federado en la latencia de la aplicación del equipo")

    # ---- 13. dose-response (manual block)
    def fig_dose(self, name="fig13_dosis"):
        rows = self.updates(blocks=("dose",))
        rows = [u for u in rows if u.get("workload_target_pct") is not None and u.get("stress") is not None]
        if len(rows) < 4:
            return self.skip(name, "bloque dose no ejecutado")
        plt = self.plt
        fig, ax = plt.subplots(figsize=(3.8, 2.8))
        for dev, col in zip(sorted({u["device_label"] for u in rows}), ["#257de0", "#f47230"]):
            d = [u for u in rows if u["device_label"] == dev]
            ax.scatter([u["workload_target_pct"] for u in d], [u["health_weight"] for u in d], s=18, color=col, label=dev)
        ax.set(xlabel="demanda de la carga (% CPU)", ylabel="salud h_k", title="Dosis-respuesta")
        ax.legend(frameon=False)
        self.save(fig, name, "Dosis-respuesta: salud según la demanda de la carga")

    # ---- statistics and tables
    def comparisons(self):
        main = self.blocks.get("main", {})
        abl = self.blocks.get("ablation", {})
        agn = self.blocks.get("agnostic", {})
        fam = []
        pairs = [("main", "telemetry_weighted", "fedavg", main, main), ("main", "telemetry_weighted", "fedprox", main, main),
                 ("main", "telemetry_weighted", "fednova", main, main), ("main", "fednova_health", "fednova", main, main),
                 ("ablation", "telemetry_weighted", "telemetry_work", main, abl),
                 ("ablation", "telemetry_weighted", "telemetry_hw", main, abl),
                 ("agnostic", "telemetry_weighted", "fedavg", agn, agn)]
        for metric in ("final_acc", "rounds_to_target", "minutes_to_target"):
            for blk, a, b, A, B in pairs:
                if a in A and b in B:
                    t = paired_test({s: m[metric] for s, m in A[a].items()}, {s: m[metric] for s, m in B[b].items()})
                    t.update(block=blk, a=a, b=b, metric=metric,
                             confirmatory=(a, b, metric) == CONFIRMATORY and blk == "main")
                    fam.append(t)
        for metric in ("final_acc", "rounds_to_target", "minutes_to_target"):
            expl = [t for t in fam if t["metric"] == metric and not t["confirmatory"]]
            for t, adj in zip(expl, holm([t["p"] for t in expl])):
                t["p_holm"] = adj
        self.stats["tests"] = fam
        conf = next((t for t in fam if t["confirmatory"]), None)
        self.stats["confirmatory"] = conf
        # Summary table per strategy (main block)
        lines, csv = [], ["block,strategy,n,final_acc_mean,final_acc_sd,rounds_to_target_median,"
                          "minutes_to_target_mean,reached"]
        for blk in ("main", "ablation", "agnostic"):
            for s, runs in self.blocks.get(blk, {}).items():
                fa = [m["final_acc"] for m in runs.values()]
                rt = [m["rounds_to_target"] for m in runs.values()]
                mt = [m["minutes_to_target"] for m in runs.values()]
                reached = sum(m["reached"] for m in runs.values())
                sd = float(np.std(fa, ddof=1)) if len(fa) > 1 else 0.0
                csv.append(f"{blk},{s},{len(fa)},{np.mean(fa):.4f},{sd:.4f},{np.median(rt):.1f},{np.mean(mt):.1f},{reached}")
                lines.append(f"{blk} & {STRATEGY_LABELS.get(s, s)} & {len(fa)} & {100 * np.mean(fa):.2f} $\\pm$ "
                             f"{100 * sd:.2f} & {np.median(rt):.0f} & {np.mean(mt):.1f} & {reached}/{len(fa)} \\\\")
        (self.out / "tab_resumen.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
        (self.out / "tab_resumen.tex").write_text(
            "\\begin{tabular}{llrrrrr}\n\\toprule\nBloque & Estrategia & n & Precisión final (\\%) & "
            "Rondas al objetivo & Min. al objetivo & Alcanzó \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
        tl = []
        for t in fam:
            p = "-" if t["p"] is None else f"{t['p']:.3f}"
            ph = "conf." if t["confirmatory"] else ("-" if t.get("p_holm") is None else f"{t['p_holm']:.3f}")
            ci = "-" if not t["ci95"] else f"[{t['ci95'][0]:.3g}, {t['ci95'][1]:.3g}]"
            rb = "-" if t["rank_biserial"] is None else f"{t['rank_biserial']:.2f}"
            md = "-" if t["median_diff"] is None else f"{t['median_diff']:.3g}"
            tl.append(f"{t['metric'].replace('_', ' ')} & {STRATEGY_LABELS.get(t['a'], t['a'])} vs "
                      f"{STRATEGY_LABELS.get(t['b'], t['b'])} & {t['n']} & {md} {ci} & {rb} & {p} & {ph} \\\\")
        (self.out / "tab_pruebas.tex").write_text(
            "\\begin{tabular}{llrlrrr}\n\\toprule\nMétrica & Comparación & n & Dif. mediana [IC 95\\%] & "
            "$r_{rb}$ & $p$ & $p$ Holm \\\\\n\\midrule\n" + "\n".join(tl) + "\n\\bottomrule\n\\end{tabular}\n",
            encoding="utf-8")

    # ---- everything
    def build(self) -> Path:
        self.fig_accuracy()
        self.fig_paired("rounds_to_target", "rondas hasta el objetivo", "fig02a_rondas_objetivo",
                        "Rondas hasta el objetivo (pareado por semilla)")
        self.fig_paired("minutes_to_target", "minutos hasta el objetivo", "fig02b_minutos_objetivo",
                        "Minutos hasta el objetivo (pareado por semilla)")
        self.fig_paired("final_acc", "precisión final (últimas 3 rondas)", "fig03_precision_final",
                        "Precisión final por estrategia (pareado por semilla)")
        self.fig_weights()
        self.fig_telemetry()
        self.fig_roc()
        self.fig_loo()
        self.fig_ablation()
        self.fig_overhead()
        self.fig_hardware()
        self.fig_classes()
        self.fig_latency()
        self.fig_dose()
        self.fig_accuracy(block="agnostic", name="fig14_agnostico")
        self.comparisons()
        self.stats["runs_per_block"] = {b: {s: sorted(v) for s, v in st.items()} for b, st in self.blocks.items()}
        (self.out / "stats.json").write_text(json.dumps(self.stats, indent=2, default=str), encoding="utf-8")
        self.readme()
        return self.out

    def fig_ablation(self, name="fig08_ablacion"):
        main = self.blocks.get("main", {})
        abl = self.blocks.get("ablation", {})
        if "telemetry_weighted" not in main or not abl:
            return self.skip(name, "faltan corridas de la propuesta o de la ablación")
        merged = {"telemetry_weighted": main["telemetry_weighted"], **abl}
        self.blocks["_ablation_view"] = merged
        self.fig_paired("final_acc", "precisión final", name, "Ablación: combinado vs trabajo vs hardware",
                        block="_ablation_view", order=["telemetry_weighted", "telemetry_work", "telemetry_hw"])
        del self.blocks["_ablation_view"]

    def readme(self):
        conf = self.stats.get("confirmatory")
        lines = [f"# Informe de la campaña {self.data['campaign']}", "",
                 f"Corridas completas usadas: {len(self.data['runs'])}.", ""]
        if conf and conf.get("p") is not None:
            lines += ["## Prueba confirmatoria (H1/H3)", "",
                      f"Propuesta vs FedAvg, precisión final, n = {conf['n']} semillas: diferencia mediana "
                      f"{conf['median_diff']:.4f} (IC 95 % {conf['ci95'][0]:.4f} a {conf['ci95'][1]:.4f}), "
                      f"r_rb = {conf['rank_biserial']:.2f}, Wilcoxon exacto p = {conf['p']:.3f}.", ""]
        lines += ["## Figuras", ""] + [f"- `{n}.pdf` — {t}" for n, t in self.made]
        if self.skipped:
            lines += ["", "## Pendientes (aún sin datos)", ""] + [f"- `{n}` — {w}" for n, w in self.skipped]
        lines += ["", "Tablas: `tab_resumen.tex/csv`, `tab_pruebas.tex`. Todos los números: `stats.json`."]
        (self.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ========================================================================= CLI

def main(argv=None) -> int:
    from fl_edge.campaign import load as load_campaign

    p = argparse.ArgumentParser(description="Análisis de la campaña: figuras, tablas y estadística")
    p.add_argument("config", help="experiments/campaign.yaml")
    p.add_argument("--out", help="carpeta de salida (por defecto results/<campaña>/report)")
    args = p.parse_args(argv)
    cfg = load_campaign(args.config)
    data = load(cfg["name"])
    out = Path(args.out) if args.out else ROOT / "results" / cfg["name"] / "report"
    rep = Report(data, out)
    rep.build()
    print(f"[analysis] {len(data['runs'])} corridas completas | {len(rep.made)} figuras | "
          f"{len(rep.skipped)} pendientes | {out}")
    conf = rep.stats.get("confirmatory")
    if conf and conf.get("p") is not None:
        print(f"[analysis] confirmatoria (propuesta vs FedAvg, precisión final): n={conf['n']} "
              f"dif. mediana {conf['median_diff']:.4f} p={conf['p']:.3f}")
    for n, w in rep.skipped:
        print(f"[analysis]   pendiente {n}: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
