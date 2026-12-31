"""Step A6: campaign analysis on synthetic data (no database)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

from fl_edge import analysis  # noqa: E402

DEVICES = ["NODE001", "NODE003", "VPNNODE001"]


def synthetic(rounds=20):
    rng = np.random.default_rng(0)
    data = {"campaign": "test", "runs": [], "rounds": {}, "updates": {}, "workload": []}
    t = datetime(2027, 1, 1)
    blocks = {"main": ["fedavg", "fedprox", "fednova", "fednova_health", "telemetry_weighted"],
              "ablation": ["telemetry_work", "telemetry_hw"], "agnostic": ["fedavg", "telemetry_weighted"]}
    for block, strategies in blocks.items():
        for seed in range(1, 7 if block != "agnostic" else 4):
            for s in strategies:
                rid = f"{block}-{s}-{seed}"
                bonus = 0.01 if s == "telemetry_weighted" else 0.0
                data["runs"].append({"run_id": rid, "block": block, "strategy": s, "seed": seed,
                                     "started_at_utc": t, "ended_at_utc": t + timedelta(minutes=33),
                                     "target_accuracy": 0.85, "dataset": "har"})
                rs, us = [], []
                for r in range(1, rounds + 1):
                    acc = 0.95 - 0.4 * np.exp(-r / 2) + bonus + rng.normal(0, 0.003)
                    rs.append({"run_id": rid, "round_number": r, "central_accuracy": acc, "central_loss": 1 - acc,
                               "round_duration_s": 100.0, "telemetry_query_ms": 60.0, "health_ms": 2.0,
                               "aggregation_ms": 5.0, "loo_ms": 300.0, "calibration": r == 1})
                    for d in DEVICES:
                        peak = d != "VPNNODE001" and r % 5 == 0
                        stress = 0.1 + (0.15 if peak else 0) + rng.normal(0, 0.02)
                        ts = t + timedelta(seconds=100 * r)
                        us.append({"run_id": rid, "round_number": r, "device_label": d, "num_examples": 2000,
                                   "expected_steps": 300, "time_budget_s_used": 15, "cpu_psi": 10 + 20 * peak,
                                   "freq_ratio": 0.8, "temp_max": 70, "sig_work": 0.1 * peak, "sig_cpu": 0.3 * peak,
                                   "sig_freq": 0.2, "sig_mem": 0.0, "sig_temp": 0.4, "stress": stress,
                                   "health_weight": float(np.exp(-2 * stress)), "aggregation_weight": 1 / 3,
                                   "calibration": r == 1, "loo_delta_loss": 0.02 - 0.05 * stress,
                                   "class_counts": json.dumps({str(k): int(rng.integers(10, 500)) for k in range(6)}),
                                   "client_setup_s": 7 if d == "NODE001" else 40,
                                   "stress_profile": "none" if d == "VPNNODE001" else ("peak" if peak else "base"),
                                   "workload_target_pct": None if d == "VPNNODE001" else (80 if peak else 15),
                                   "workload_peak_frac": None if d == "VPNNODE001" else (1.0 if peak else 0.0),
                                   "train_started_utc": ts, "train_ended_utc": ts + timedelta(seconds=40)})
                data["rounds"][rid], data["updates"][rid] = rs, us
                t += timedelta(minutes=40)
    t0 = data["runs"][0]["started_at_utc"]
    for i in range(3000):
        ts = t0 + timedelta(seconds=5 * i)
        for d in ("NODE001", "NODE003"):
            data["workload"].append({"id_device": d, "phase": "base", "target_pct": 15, "cpu_pct": 15,
                                     "latency_p95_ms": 1.0 + rng.random(), "collected_at_utc": ts})
    return data


def test_report_builds_every_figure_and_the_confirmatory_test(tmp_path):
    rep = analysis.Report(synthetic(), tmp_path)
    out = rep.build()
    names = {n for n, _ in rep.made}
    assert {"fig01_precision", "fig03_precision_final", "fig04_pesos", "fig06_roc", "fig07_loo",
            "fig08_ablacion", "fig09_sobrecarga", "fig11_clases", "fig12_latencia", "fig14_agnostico"} <= names
    assert ("fig13_dosis", "bloque dose no ejecutado") in rep.skipped
    for n in names:
        assert (out / f"{n}.pdf").exists() and (out / f"{n}.png").exists()
    stats = json.loads((out / "stats.json").read_text())
    conf = stats["confirmatory"]
    assert conf["n"] == 6 and conf["median_diff"] > 0 and conf["p"] == pytest.approx(0.03125)
    assert stats["h4_detection"]["stress"]["auc"] > 0.9            # peaks are detected
    assert stats["h4_loo_spearman"]["stress"]["rho"] < 0           # more stress, less contribution
    assert stats["h5_overhead_pct"]["fedavg"]["median"] == pytest.approx(6.7e-2, rel=0.01)
    assert (out / "tab_resumen.tex").read_text().count("\\\\") >= 9
    assert "Prueba confirmatoria" in (out / "README.md").read_text()


def test_report_with_few_runs_skips_what_it_cannot_draw(tmp_path):
    data = synthetic()
    keep = {r["run_id"] for r in data["runs"] if r["block"] == "main" and r["seed"] == 1
            and r["strategy"] == "fedprox"}
    data["runs"] = [r for r in data["runs"] if r["run_id"] in keep]
    rep = analysis.Report(data, tmp_path)
    rep.build()
    assert any(n == "fig03_precision_final" for n, _ in rep.skipped)
    assert (tmp_path / "README.md").exists() and (tmp_path / "stats.json").exists()


def test_holm_and_paired_test():
    assert analysis.holm([0.01, 0.04, None, 0.03]) == [0.03, 0.06, None, 0.06]
    t = analysis.paired_test({1: 0.9, 2: 0.91, 3: 0.92}, {1: 0.89, 2: 0.9, 3: 0.91})
    assert t["n"] == 3 and t["rank_biserial"] == 1.0 and t["median_diff"] == pytest.approx(0.01)
