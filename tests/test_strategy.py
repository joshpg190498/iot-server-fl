"""Tests de TelemetryWeightedFedAvg contra la API real de Flower (FedAvg, ArrayRecord).

    uv run pytest -v tests/test_strategy.py
    # con BD de prueba (001..007 aplicados): lee telemetría y registra la ronda
    PG_TEST_URL=postgresql://user:pass@host:5432/db uv run pytest -v tests/test_strategy.py
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import numpy as np
import pytest

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedAvg

from fl_edge.strategies.registry import get_strategy


def reply(value: float, n: int, device: str = "", node_id: int = 1, steps=(100, 100),
          t=(1_000.0, 1_060.0)) -> Message:
    msg = Mock(spec=Message)
    msg.content = RecordDict({
        "arrays": ArrayRecord([np.full((2, 2), value, dtype=np.float32), np.array([value], dtype=np.float32)]),
        "metrics": MetricRecord({"num-examples": n, "train_loss": 0.5, "train_accuracy": 0.8,
                                 "steps-done": steps[0], "steps-planned": steps[1],
                                 "train_started_unix": t[0], "train_ended_unix": t[1]}),
        "node-info": ConfigRecord({"device-id": device}),
    })
    msg.has_error.side_effect = lambda: False
    msg.has_content.side_effect = lambda: True
    msg.metadata = Mock(src_node_id=node_id)
    return msg


def first_array(arrays: ArrayRecord) -> np.ndarray:
    return next(iter(arrays.values())).numpy()


def make(name="telemetry_weighted", **kw):
    # calibration_rounds=0 and missing_hw_stress=None: these tests check the formula
    # without the v3 baseline and with the old (neutral) missing-telemetry rule
    base = dict(fraction_evaluate=0.0, min_train_nodes=2, min_available_nodes=2,
                persist=False, telemetry_grace_s=0.0, db_url="postgresql://nadie@127.0.0.1:1/x",
                calibration_rounds=0, health_overrides={"missing_hw_stress": None})
    base.update(kw)
    return get_strategy(name, **base)


def test_gamma_zero_matches_fedavg_exactly():
    replies = lambda: [reply(1.0, 600, steps=(10, 100)), reply(5.0, 400)]  # noqa: E731
    ours, _ = make(gamma=0.0).aggregate_train(1, replies())
    ref, _ = FedAvg(fraction_evaluate=0.0).aggregate_train(1, replies())
    np.testing.assert_allclose(first_array(ours), first_array(ref))
    np.testing.assert_allclose(first_array(ours), 1.0 * 0.6 + 5.0 * 0.4)


def test_work_deficit_down_weights_slow_node_without_db():
    # Sin BD (conexión imposible): solo el efecto (pasos) actúa; hardware neutral.
    s = make(gamma=1.0)
    arrays, metrics = s.aggregate_train(1, [reply(0.0, 500, "", 1, steps=(25, 100)),
                                            reply(10.0, 500, "", 2, steps=(100, 100))])
    slow, fast = s.last_round
    assert slow["sig_work"] == pytest.approx(0.75) and slow["missing_hw"]
    assert slow["weight_share"] < 0.5 < fast["weight_share"]
    # el promedio se corre hacia el nodo que completó su trabajo
    assert first_array(arrays)[0, 0] == pytest.approx(10.0 * fast["weight_share"], rel=1e-5)
    # la clave temporal de peso no queda en los replies ni en las métricas agregadas
    assert "fl-weight" not in metrics


def test_hw_variant_ignores_work():
    s = make("telemetry_hw", gamma=2.0)
    s.aggregate_train(1, [reply(0.0, 500, steps=(10, 100)), reply(1.0, 500)])
    assert all(r["health"] == 1.0 for r in s.last_round)  # sin telemetría y sin efecto -> neutral


def test_calibration_round_is_neutral_and_then_capacity_is_not_penalized():
    # NODE-PI3 is slow by design: 150 of 625 steps in 60 s (2.5 steps/s), always.
    # NODE-PI4 completes everything. Round 1 calibrates (neutral weights); in round 2
    # the slow device is compared with its own baseline, so it keeps its weight.
    s = make(gamma=1.0, calibration_rounds=1)
    replies = lambda: [reply(0.0, 500, "NODE-PI3", 1, steps=(150, 625)),  # noqa: E731
                       reply(1.0, 500, "NODE-PI4", 2, steps=(625, 625))]
    s.aggregate_train(1, replies())
    assert all(r["calibration"] for r in s.last_round)
    assert [r["weight_share"] for r in s.last_round] == pytest.approx([0.5, 0.5])
    assert s.baselines["NODE-PI3"].steps_per_sec == pytest.approx(2.5)

    s.aggregate_train(2, replies())
    pi3, pi4 = s.last_round
    assert pi3["expected_steps"] == pytest.approx(150) and pi3["sig_work"] == pytest.approx(0.0)
    assert pi3["weight_share"] == pytest.approx(0.5)

    # Round 3: the Pi 3 is degraded (half of its own speed) -> now it loses weight.
    s.aggregate_train(3, [reply(0.0, 500, "NODE-PI3", 1, steps=(75, 625)),
                          reply(1.0, 500, "NODE-PI4", 2, steps=(625, 625))])
    pi3, pi4 = s.last_round
    assert pi3["sig_work"] == pytest.approx(0.5)
    assert pi3["weight_share"] < 0.5 < pi4["weight_share"]


def test_missing_telemetry_penalty_is_applied_by_the_strategy():
    # Without DB nobody has telemetry: with the step-3 policy both get H = 0.5.
    s = make(gamma=1.0, health_overrides={"missing_hw_stress": 0.5})
    s.aggregate_train(1, [reply(0.0, 500, "A", 1), reply(1.0, 500, "B", 2)])
    assert all(r["missing_hw"] and r["hw_stress"] == pytest.approx(0.5) for r in s.last_round)
    assert all(r["telemetry_source"] == "none" for r in s.last_round)


def _global(value: float) -> ArrayRecord:
    return ArrayRecord([np.full((2, 2), value, dtype=np.float32), np.array([value], dtype=np.float32)])


def test_baselines_force_gamma_zero_and_only_fedprox_keeps_mu():
    assert make("fedavg", gamma=2.0, proximal_mu=0.1).gamma == 0.0
    assert make("fedavg", proximal_mu=0.1).proximal_mu == 0.0
    assert make("fedprox", gamma=2.0, proximal_mu=0.1).proximal_mu == pytest.approx(0.1)
    assert make("fedprox", gamma=2.0, proximal_mu=0.1).gamma == 0.0
    assert make("fednova", gamma=2.0).gamma == 0.0
    assert make("fednova_health", gamma=2.0).gamma == 2.0
    assert make("telemetry_weighted", gamma=2.0).gamma == 2.0


def test_configure_train_sends_momentum_and_proximal_mu():
    s = make("fedprox", proximal_mu=0.05, local_momentum=0.8)
    grid = Mock()
    grid.get_node_ids.return_value = [1, 2]
    msgs = list(s.configure_train(1, _global(0.0), ConfigRecord({"lr": 0.01}), grid))
    cfg = msgs[0].content["config"]
    assert cfg["proximal-mu"] == pytest.approx(0.05) and cfg["local-momentum"] == pytest.approx(0.8)


def test_fednova_with_equal_steps_matches_fedavg():
    replies = lambda: [reply(1.0, 600, "A", 1, steps=(100, 100)),  # noqa: E731
                       reply(5.0, 400, "B", 2, steps=(100, 100))]
    nova = make("fednova", local_momentum=0.9)
    nova._global_arrays = _global(0.0)
    arrays, _ = nova.aggregate_train(1, replies())
    np.testing.assert_allclose(first_array(arrays), 1.0 * 0.6 + 5.0 * 0.4, rtol=1e-5)


def test_fednova_normalizes_by_local_steps():
    # A trained 4x more steps than B in the opposite direction with the same per-step
    # strength: FedAvg (equal data) lands at 1.5, FedNova cancels them at 0.
    replies = lambda: [reply(4.0, 500, "A", 1, steps=(400, 400)),  # noqa: E731
                       reply(-1.0, 500, "B", 2, steps=(100, 400))]
    avg, _ = make("fedavg").aggregate_train(1, replies())
    nova = make("fednova", local_momentum=0.0)
    nova._global_arrays = _global(0.0)
    arrays, _ = nova.aggregate_train(1, replies())
    assert first_array(avg)[0, 0] == pytest.approx(1.5)
    assert first_array(arrays)[0, 0] == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- con BD
PG = os.getenv("PG_TEST_URL")
pg = pytest.mark.skipif(not PG, reason="PG_TEST_URL no definido")


def _seed_telemetry(conn, device: str, t0: datetime, seconds: int, cpu_psi_pct: float, freq: float,
                    temp: float):
    """Muestras cada 5 s, como el perfil experimental; PSI acumulado coherente con cpu_psi_pct."""
    with conn.cursor() as cur:
        cur.execute("INSERT INTO DEVICES (ID_DEVICE, DESCRIPTION) VALUES (%s, 'test') ON CONFLICT DO NOTHING",
                    (device,))
        for table in ("PRESSURE_STALL", "CPU_FREQUENCY", "CPU_TEMPERATURE"):
            cur.execute(f"DELETE FROM {table} WHERE ID_DEVICE = %s", (device,))
        total = 1_000_000
        for i in range(-2, seconds // 5 + 3):
            ts = t0 + timedelta(seconds=5 * i)
            total += int(cpu_psi_pct / 100 * 5e6)
            cur.execute("""INSERT INTO PRESSURE_STALL (ID_DEVICE, CPU_SOME_AVG10, CPU_SOME_AVG60, CPU_SOME_TOTAL,
                           MEM_SOME_AVG10, MEM_FULL_AVG10, MEM_SOME_TOTAL, MEM_FULL_TOTAL, COLLECTED_AT_UTC)
                           VALUES (%s,%s,%s,%s,0,0,%s,0,%s)""", (device, cpu_psi_pct, cpu_psi_pct, total, 500, ts))
            cur.execute("""INSERT INTO CPU_FREQUENCY (ID_DEVICE, CUR_FREQ_MHZ, MAX_FREQ_MHZ, FREQ_RATIO, COLLECTED_AT_UTC)
                           VALUES (%s, %s, 1800, %s, %s)""", (device, 1800 * freq, freq, ts))
            cur.execute("""INSERT INTO CPU_TEMPERATURE (ID_DEVICE, SENSOR_KEY, TEMPERATURE, COLLECTED_AT_UTC)
                           VALUES (%s, 'cpu_thermal', %s, %s)""", (device, temp, ts))
    conn.commit()


@pg
def test_end_to_end_with_real_telemetry_and_persistence():
    import psycopg

    t0 = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0) - timedelta(minutes=5)
    start, end = t0.replace(tzinfo=timezone.utc).timestamp(), (t0 + timedelta(seconds=60)).replace(
        tzinfo=timezone.utc).timestamp()
    with psycopg.connect(PG) as conn:
        _seed_telemetry(conn, "TEST-HEALTHY", t0, 60, cpu_psi_pct=0.0, freq=1.0, temp=55)
        _seed_telemetry(conn, "TEST-STRESSED", t0, 60, cpu_psi_pct=90.0, freq=1.0, temp=62)
        # A4: inference workload (ground truth). STRESSED is in a peak for 2/3 of the window
        if conn.execute("SELECT to_regclass('public.workload')").fetchone()[0]:
            conn.execute("DELETE FROM WORKLOAD WHERE ID_DEVICE IN ('TEST-HEALTHY', 'TEST-STRESSED')")
            for i in range(12):
                ts = t0 + timedelta(seconds=5 * i)
                conn.execute("INSERT INTO WORKLOAD (ID_DEVICE, PROFILE, PHASE, TARGET_PCT, CPU_PCT, COLLECTED_AT_UTC) "
                             "VALUES ('TEST-HEALTHY', 'cycle', 'base', 25, 24, %s)", (ts,))
                peak = i >= 4
                conn.execute("INSERT INTO WORKLOAD (ID_DEVICE, PROFILE, PHASE, TARGET_PCT, CPU_PCT, COLLECTED_AT_UTC) "
                             "VALUES ('TEST-STRESSED', 'cycle', %s, %s, %s, %s)",
                             ("peak" if peak else "base", 80 if peak else 25, 79 if peak else 25, ts))

    run_id = f"pytest-{time.time():.0f}"
    s = make(gamma=1.0, db_url=PG, persist=True, run_id=run_id, model_name="itest-strategy")
    arrays, _ = s.aggregate_train(1, [
        reply(0.0, 500, "TEST-HEALTHY", 11, steps=(100, 100), t=(start, end)),
        reply(1.0, 500, "TEST-STRESSED", 22, steps=(40, 100), t=(start, end)),
    ])
    healthy, stressed = s.last_round
    # PSI exacto por contadores acumulados ≈ 90 %
    assert stressed["cpu_psi"] == pytest.approx(90.0, abs=0.5)
    assert healthy["cpu_psi"] == pytest.approx(0.0, abs=0.5)
    assert stressed["samples"] >= 12 and stressed["temp_max"] == 62
    assert stressed["weight_share"] < healthy["weight_share"]
    if "workload_peak_frac" in stressed and stressed["workload_peak_frac"] is not None:
        assert stressed["stress_profile"] == "peak" and healthy["stress_profile"] == "base"
        assert stressed["workload_peak_frac"] == pytest.approx(8 / 12, abs=0.1)
    s.record_central(1, 0.87, 0.35)

    with psycopg.connect(PG) as conn:
        rows = conn.execute("""
            SELECT u.DEVICE_LABEL, u.ID_DEVICE, u.STEPS_DONE, round(u.CPU_PSI::numeric, 1),
                   u.HEALTH_WEIGHT, u.AGGREGATION_WEIGHT, r.CENTRAL_ACCURACY, r.STATUS
            FROM UPDATES_FL u JOIN ROUND_FL r ON r.ID = u.ID_ROUND_FL
            WHERE r.RUN_ID = %s ORDER BY u.NODE_ID""", (run_id,)).fetchall()
        conn.execute("DELETE FROM MODEL WHERE NAME = 'itest-strategy'")
    assert [r[0] for r in rows] == ["TEST-HEALTHY", "TEST-STRESSED"]
    assert rows[1][1] == "TEST-STRESSED" and rows[1][2] == 40
    assert rows[1][4] < rows[0][4] == 1.0
    assert sum(r[5] for r in rows) == pytest.approx(1.0)
    assert rows[0][6] == pytest.approx(0.87) and rows[0][7] == "completed"


def test_round_info_and_update_quality_are_recorded():
    # Step 5: timings for H5 and the quality of each update, without a database
    s = make(gamma=1.0)
    s.configure_train(1, ArrayRecord([np.zeros((2, 2), np.float32), np.zeros(1, np.float32)]),
                      ConfigRecord({}), Mock(get_node_ids=Mock(return_value=[1, 2])))
    s.aggregate_train(1, [reply(1.0, 500, node_id=1), reply(3.0, 500, node_id=2)])
    info = s.round_info[1]
    assert info["participants"] == 2 and info["failures"] == 0
    assert info["train_phase_s"] is not None and info["health_ms"] >= 0 and info["aggregation_ms"] >= 0
    a, b = s.last_round
    assert a["update_norm"] == pytest.approx(np.sqrt(5)) and b["update_norm"] == pytest.approx(3 * np.sqrt(5))
    assert a["cosine_to_agg"] == pytest.approx(1.0) and b["cosine_to_agg"] == pytest.approx(1.0)


def test_leave_one_out_measures_each_update_contribution():
    # Step A3: "validation loss" = distance of the aggregated value to 1.0. Node 1 sends
    # 1.0 (helps), node 2 sends 3.0 (hurts): removing node 2 lowers the loss.
    s = make(gamma=0.0)

    def loo(arrays):
        v = float(first_array(arrays).mean())
        return abs(v - 1.0), 1.0 - min(abs(v - 1.0), 1.0)

    s.loo_fn = loo
    s.configure_train(1, _global(0.0), ConfigRecord({}), Mock(get_node_ids=Mock(return_value=[1, 2, 3])))
    s.aggregate_train(1, [reply(1.0, 500, node_id=1), reply(1.0, 500, node_id=2), reply(3.0, 500, node_id=3)])
    good, _, bad = s.last_round
    assert good["loo_delta_loss"] > 0 and bad["loo_delta_loss"] < 0
    assert bad["loo_delta_loss"] == pytest.approx(0.0 - 2 / 3)   # without it: exactly 1.0
    info = s.round_info[1]
    assert info["val_loss"] == pytest.approx(2 / 3) and info["loo_ms"] >= 0


def test_configure_train_sends_server_round_for_client_seeds():
    s = make()
    msgs = list(s.configure_train(4, _global(0.0), ConfigRecord({"seed": 7}),
                                  Mock(get_node_ids=Mock(return_value=[1, 2]))))
    assert all(int(m.content["config"]["server-round"]) == 4 for m in msgs)


def test_abort_on_failure_stops_campaign_runs():
    from fl_edge.strategy import RunAborted

    failed = Mock()
    failed.has_error.return_value = True
    failed.error.reason = "Node Unavailable"
    failed.error.code = 0
    failed.metadata.src_node_id = 3
    s = make()
    s.configure_train(1, _global(0.0), ConfigRecord({}), Mock(get_node_ids=Mock(return_value=[1, 2, 3])))
    s.abort_on_failure = True
    with pytest.raises(RunAborted):
        s.aggregate_train(1, [reply(1.0, 500, node_id=1), reply(1.0, 500, node_id=2), failed])
    s2 = make()                       # production behaviour: goes on with the others
    s2.configure_train(1, _global(0.0), ConfigRecord({}), Mock(get_node_ids=Mock(return_value=[1, 2, 3])))
    arrays, _ = s2.aggregate_train(1, [reply(1.0, 500, node_id=1), reply(1.0, 500, node_id=2), failed])
    assert arrays is not None and s2.round_info[1]["failures"] == 1
