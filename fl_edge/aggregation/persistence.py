"""Registro de cada ronda y de cada actualización en ROUND_FL / UPDATES_FL.

Es la tabla que alimenta el dashboard MLOps y el análisis del Capítulo 4
(h_k y ω_k por dispositivo y ronda). Requiere 004, 006, 007 y 010_campaign_tracking.sql.
Las funciones lanzan excepción; quien las llama decide (la estrategia nunca
deja que un fallo de registro tumbe el entrenamiento).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable


def _model_id(cur, model_name: str) -> int:
    cur.execute(
        """INSERT INTO MODEL (NAME) VALUES (%s)
           ON CONFLICT (NAME) DO UPDATE SET NAME = EXCLUDED.NAME RETURNING ID""",
        (model_name,),
    )
    return cur.fetchone()[0]


ROUND_INFO_COLS = ["CALIBRATION", "PARTICIPANTS", "FAILURES", "TRAIN_PHASE_S", "TELEMETRY_GRACE_S",
                   "TELEMETRY_QUERY_MS", "HEALTH_MS", "AGGREGATION_MS",
                   # 011: leave-one-out on the server validation set
                   "VAL_LOSS", "VAL_ACCURACY", "LOO_MS"]


def upsert_round(conn, *, model_name: str, run_id: str, server_round: int, strategy: str,
                 variant: str, gamma: float, lam: float, info: Dict[str, Any] | None = None) -> int:
    info = info or {}
    extra = [info.get(c.lower()) for c in ROUND_INFO_COLS]
    cols = ", ".join(ROUND_INFO_COLS)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in ROUND_INFO_COLS)
    with conn.cursor() as cur:
        id_model = _model_id(cur, model_name)
        cur.execute(
            f"""INSERT INTO ROUND_FL (ID_MODEL, RUN_ID, ROUND_NUMBER, STRATEGY, VARIANT, GAMMA, LAMBDA,
                   STATUS, {cols})
               VALUES (%s, %s, %s, %s, %s, %s, %s, 'aggregated', {', '.join(['%s'] * len(ROUND_INFO_COLS))})
               ON CONFLICT (ID_MODEL, RUN_ID, ROUND_NUMBER) DO UPDATE SET
                   STRATEGY = EXCLUDED.STRATEGY, VARIANT = EXCLUDED.VARIANT,
                   GAMMA = EXCLUDED.GAMMA, LAMBDA = EXCLUDED.LAMBDA, STATUS = 'aggregated', {updates}
               RETURNING ID""",
            (id_model, run_id, server_round, strategy, variant, gamma, lam, *extra),
        )
        return cur.fetchone()[0]


def insert_updates(conn, round_id: int, rows: Iterable[Dict[str, Any]]) -> None:
    cols = ["ID_ROUND_FL", "NODE_ID", "ID_DEVICE", "DEVICE_LABEL", "NUM_EXAMPLES",
            "TRAIN_STARTED_UTC", "TRAIN_ENDED_UTC", "STEPS_DONE", "STEPS_PLANNED",
            "TRAIN_LOSS", "TRAIN_ACCURACY", "CPU_PSI", "MEM_PSI", "FREQ_RATIO", "TEMP_MAX",
            "LOAD_PER_CORE", "RAM_PCT", "TELEMETRY_SAMPLES", "SIG_WORK", "SIG_CPU", "SIG_FREQ",
            "SIG_MEM", "SIG_TEMP", "HW_STRESS", "STRESS", "HEALTH_WEIGHT", "AGGREGATION_WEIGHT",
            "EXPECTED_STEPS", "CALIBRATION", "TELEMETRY_SOURCE",
            # 010: update quality, what the client used, client timings
            "UPDATE_NORM", "COSINE_TO_AGG", "LOO_DELTA_LOSS", "LOO_DELTA_ACC", "PARTITION_ID", "LABEL_ENTROPY", "CLASS_COUNTS",
            "MOMENTUM_USED", "PROXIMAL_MU_USED", "TIME_BUDGET_S_USED", "CLIENT_RECEIVED_UTC",
            "CLIENT_SETUP_S", "STRESS_PROFILE",
            # 012: inference workload during the training window (ground truth)
            "WORKLOAD_TARGET_PCT", "WORKLOAD_CPU_PCT", "WORKLOAD_PEAK_FRAC"]
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols[2:])
    sql = (f"INSERT INTO UPDATES_FL ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
           f"ON CONFLICT (ID_ROUND_FL, NODE_ID) DO UPDATE SET {updates}")
    with conn.cursor() as cur:
        for r in rows:
            label = r.get("device_label") or None
            # ID_DEVICE es FK a DEVICES: solo si el dispositivo está registrado
            id_device = None
            if label:
                cur.execute("SELECT 1 FROM DEVICES WHERE ID_DEVICE = %s", (label,))
                id_device = label if cur.fetchone() else None
            cur.execute(sql, (round_id, r["node_id"], id_device, label, r.get("num_examples"),
                              r.get("window_start"), r.get("window_end"), r.get("steps_done"),
                              r.get("steps_planned"), r.get("train_loss"), r.get("train_accuracy"),
                              r.get("cpu_psi"), r.get("mem_psi"), r.get("freq_ratio"), r.get("temp_max"),
                              r.get("load_per_core"), r.get("ram_pct"), r.get("samples"),
                              r.get("sig_work"), r.get("sig_cpu"), r.get("sig_freq"), r.get("sig_mem"),
                              r.get("sig_temp"), r.get("hw_stress"), r.get("stress"),
                              r.get("health"), r.get("weight_share"),
                              r.get("expected_steps"), bool(r.get("calibration", False)),
                              r.get("telemetry_source"),
                              r.get("update_norm"), r.get("cosine_to_agg"),
                              r.get("loo_delta_loss"), r.get("loo_delta_acc"),
                              _int(r.get("partition_id")), r.get("label_entropy"),
                              r.get("class_counts"), r.get("momentum_used"),
                              r.get("proximal_mu_used"), r.get("time_budget_s_used"),
                              _utc(r.get("msg_received_unix")), _setup_s(r),
                              r.get("stress_profile"), r.get("workload_target_pct"),
                              r.get("workload_cpu_pct"), r.get("workload_peak_frac")))


def _int(v):
    return None if v is None else int(v)


def _utc(unix):
    """Unix seconds -> naive UTC datetime (columns are TIMESTAMP in UTC)."""
    if unix is None:
        return None
    import datetime as dt

    return dt.datetime.fromtimestamp(float(unix), dt.timezone.utc).replace(tzinfo=None)


def _setup_s(r):
    """Client time from receiving the message to starting the training (TF import,
    data loading, model build): fixed cost per round and hardware class."""
    if r.get("msg_received_unix") is None or r.get("t_start") is None:
        return None
    return float(r["t_start"]) - float(r["msg_received_unix"])


def record_central(conn, *, model_name: str, run_id: str, server_round: int,
                   accuracy: float, loss: float, extra: Dict[str, Any] | None = None) -> None:
    """Tras la evaluación centralizada de la ronda: métricas del modelo global.

    extra (optional): train_accuracy, train_loss, gap, evaluation_s, round_duration_s,
    reached_target.
    """
    e = extra or {}
    with conn.cursor() as cur:
        cur.execute(
            """UPDATE ROUND_FL r SET CENTRAL_ACCURACY = %s, CENTRAL_LOSS = %s,
                   CENTRAL_TRAIN_ACCURACY = COALESCE(%s, CENTRAL_TRAIN_ACCURACY),
                   CENTRAL_TRAIN_LOSS = COALESCE(%s, CENTRAL_TRAIN_LOSS),
                   GENERALIZATION_GAP = COALESCE(%s, GENERALIZATION_GAP),
                   EVALUATION_S = COALESCE(%s, EVALUATION_S),
                   ROUND_DURATION_S = COALESCE(%s, ROUND_DURATION_S),
                   REACHED_TARGET = COALESCE(%s, REACHED_TARGET),
                   STATUS = 'completed', END_DATETIME_UTC = (NOW() AT TIME ZONE 'UTC')
               FROM MODEL m
               WHERE r.ID_MODEL = m.ID AND m.NAME = %s AND r.RUN_ID = %s AND r.ROUND_NUMBER = %s""",
            (accuracy, loss, e.get("train_accuracy"), e.get("train_loss"), e.get("gap"),
             e.get("evaluation_s"), e.get("round_duration_s"), e.get("reached_target"),
             model_name, run_id, server_round),
        )
