"""Run tracking (RUN_FL + MLflow + CSV export).

    uv run pytest -v tests/test_tracking.py
    # with a test DB (migrations 001..010 applied) and, optionally, an MLflow server:
    PG_TEST_URL=postgresql://user:pass@host:5432/db MLFLOW_TEST_URI=http://localhost:5000 \\
        uv run pytest -v tests/test_tracking.py
"""

from __future__ import annotations

import json
import os
import uuid

import pytest

from fl_edge.tracking import RunTracker, final_accuracy, rounds_to_target

INFO = {"campaign": "test", "block": "A", "strategy": "telemetry_weighted", "seed": 1,
        "stress_profile": "none", "model_name": "itest-model", "dataset": "fashion_mnist",
        "num_rounds": 3, "gamma": 1.0, "target_accuracy": 0.8}


def test_convergence_helpers():
    acc = {1: 0.5, 2: 0.82, 3: 0.79, 4: 0.85}
    assert rounds_to_target(acc, 0.8) == 2
    assert rounds_to_target(acc, 0.9) is None
    assert rounds_to_target(acc, None) is None
    assert final_accuracy(acc) == pytest.approx((0.82 + 0.79 + 0.85) / 3)
    assert final_accuracy({}) is None


def test_tracker_never_fails_without_db_or_mlflow(tmp_path):
    t = RunTracker("t-offline", INFO, {"gamma": 1.0}, db_url="postgresql://nadie@127.0.0.1:1/x",
                   mlflow_uri="", results_dir=str(tmp_path))
    t.start()
    t.log_round(0, {"test_accuracy": 0.1})          # initial model: not counted
    t.log_round(1, {"test_accuracy": 0.7})
    t.log_round(2, {"test_accuracy": 0.81, "train_phase_s": None})
    summary = t.end("completed")
    assert summary["rounds_completed"] == 2 and summary["rounds_to_target"] == 2
    run = json.loads((tmp_path / "test" / "t-offline" / "run.json").read_text())
    assert run["summary"]["final_accuracy"] == pytest.approx((0.7 + 0.81) / 2)


@pytest.mark.skipif(not os.getenv("PG_TEST_URL"), reason="PG_TEST_URL no definido")
def test_tracker_writes_run_and_exports(tmp_path):
    import psycopg

    from fl_edge.aggregation.persistence import insert_updates, record_central, upsert_round

    url = os.environ["PG_TEST_URL"]
    run_id = f"itest-{uuid.uuid4().hex[:8]}"
    t = RunTracker(run_id, INFO, {"gamma": 1.0, "lambda": 2.0}, db_url=url,
                   mlflow_uri=os.getenv("MLFLOW_TEST_URI", ""), results_dir=str(tmp_path))
    t.start()
    with psycopg.connect(url) as conn:
        rid = upsert_round(conn, model_name="itest-model", run_id=run_id, server_round=1,
                           strategy="telemetry_weighted", variant="combined", gamma=1.0, lam=2.0,
                           info={"participants": 2, "failures": 0, "train_phase_s": 61.5,
                                 "telemetry_query_ms": 12.0, "health_ms": 0.3, "aggregation_ms": 4.0,
                                 "calibration": False, "telemetry_grace_s": 5.0})
        insert_updates(conn, rid, [{"node_id": "1", "device_label": "X1", "num_examples": 100,
                                    "update_norm": 1.5, "cosine_to_agg": 0.9, "partition_id": 0,
                                    "label_entropy": 0.8, "class_counts": '{"0": 50, "1": 50}',
                                    "momentum_used": 0.9, "proximal_mu_used": 0.0,
                                    "msg_received_unix": 1000.0, "t_start": 1003.5}])
        record_central(conn, model_name="itest-model", run_id=run_id, server_round=1, accuracy=0.83,
                       loss=0.4, extra={"train_accuracy": 0.85, "gap": 0.02, "round_duration_s": 70.0,
                                        "reached_target": True})
        conn.commit()
    t.log_round(1, {"test_accuracy": 0.83, "test_loss": 0.4},
                [{"device_label": "X1", "weight_share": 1.0, "health": 0.9}])
    t.end("completed")

    with psycopg.connect(url) as conn:
        row = conn.execute("SELECT STATUS, ROUNDS_TO_TARGET, FINAL_ACCURACY, CONFIG->>'lambda' FROM RUN_FL "
                           "WHERE RUN_ID = %s", (run_id,)).fetchone()
        upd = conn.execute("SELECT u.CLIENT_SETUP_S, u.UPDATE_NORM, r.TRAIN_PHASE_S, r.REACHED_TARGET "
                           "FROM UPDATES_FL u JOIN ROUND_FL r ON r.ID = u.ID_ROUND_FL WHERE r.RUN_ID = %s",
                           (run_id,)).fetchone()
        conn.execute("DELETE FROM ROUND_FL WHERE RUN_ID = %s", (run_id,))
        conn.execute("DELETE FROM RUN_FL WHERE RUN_ID = %s", (run_id,))
    assert row[0] == "completed" and row[1] == 1 and row[2] == pytest.approx(0.83) and row[3] == "2.0"
    assert upd == (pytest.approx(3.5), pytest.approx(1.5), pytest.approx(61.5), True)
    out = tmp_path / "test" / run_id
    assert {"run.json", "rounds.csv", "updates.csv", "stress_events.csv"} <= {p.name for p in out.iterdir()}
    if os.getenv("MLFLOW_TEST_URI"):
        assert t.mlflow_run_id
