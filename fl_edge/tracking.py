"""fl_edge.tracking — record of each training run for the experiment campaign.

One RunTracker per `flwr run`. It writes the same information to two places:
  * Postgres: RUN_FL (one row per run; rounds and updates are in ROUND_FL / UPDATES_FL)
  * MLflow:   one run with tags (design factors), params (effective config),
              metrics per round (step = round) and artifacts (CSV exports)
and, at the end, exports the run to results/<campaign>/<run_id>/ as CSV files
(rounds, updates, stress events, run summary) for the analysis scripts.

Nothing here may stop the training: every failure is logged as a warning and the
tracker keeps going with what still works (DB only, MLflow only, or CSV only).

MLflow is used when MLFLOW_TRACKING_URI is set (docker-compose.deploy.yml sets it to
the MLflow server of iot-server-infra on the internal network "fedsbc").
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
import urllib.request
from logging import INFO, WARNING
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from flwr.common.logger import log
except ImportError:  # pragma: no cover
    import logging

    def log(level, msg, *args):  # type: ignore[no-redef]
        logging.getLogger("flwr").log(level, msg, *args)


def git_commit(path: str = ".") -> str:
    """Commit of the code that runs (FEDSBC_GIT_COMMIT wins; '' if unknown)."""
    if os.getenv("FEDSBC_GIT_COMMIT"):
        return os.environ["FEDSBC_GIT_COMMIT"]
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "--short=12", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("flwr", "tensorflow", "numpy"):
        try:
            module = __import__(name)
            out[name] = str(getattr(module, "__version__", ""))
        except Exception:  # noqa: BLE001
            out[name] = ""
    return out


def rounds_to_target(acc_by_round: Dict[int, float], target: Optional[float]) -> Optional[int]:
    if not target:
        return None
    hits = [r for r, acc in sorted(acc_by_round.items()) if acc >= target]
    return hits[0] if hits else None


def final_accuracy(acc_by_round: Dict[int, float], last: int = 3) -> Optional[float]:
    """Mean test accuracy of the last rounds (less noisy than the very last one)."""
    if not acc_by_round:
        return None
    values = [acc for _, acc in sorted(acc_by_round.items())][-last:]
    return float(sum(values) / len(values))


class RunTracker:
    def __init__(self, run_id: str, info: Dict[str, Any], config: Dict[str, Any], *,
                 db_url: Optional[str] = None, mlflow_uri: Optional[str] = None,
                 experiment: str = "fedsbc", results_dir: str = "results") -> None:
        self.run_id = run_id
        self.info = info                # design factors and main values (RUN_FL columns)
        self.config = config            # full effective configuration
        self.db_url = db_url
        self.mlflow_uri = mlflow_uri if mlflow_uri is not None else os.getenv("MLFLOW_TRACKING_URI", "")
        self.experiment = experiment
        campaign = str(info.get("campaign") or "adhoc")
        self.export_dir = Path(results_dir) / campaign / run_id
        self.started = time.time()
        self.acc_by_round: Dict[int, float] = {}
        self.time_to_round: Dict[int, float] = {}
        self.nodes: Dict[str, Any] = {}
        self.mlflow_run_id: Optional[str] = None
        self._client = None

    # ------------------------------------------------------------------ DB
    def _connect(self):
        try:
            import psycopg

            from fl_edge.registry.models import db_url_from_env

            return psycopg.connect(self.db_url or db_url_from_env(), connect_timeout=5)
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[tracking] sin conexión a la BD (%s)", exc)
            return None

    def _db(self, sql: str, params: tuple) -> None:
        conn = self._connect()
        if conn is None:
            return
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
            conn.commit()
        except Exception as exc:  # noqa: BLE001
            conn.rollback()
            log(WARNING, "[tracking] no se pudo escribir RUN_FL (%s)", exc)
        finally:
            conn.close()

    # -------------------------------------------------------------- MLflow
    def _mlflow_ready(self) -> bool:
        """Quick reachability check, so a missing MLflow never blocks the run."""
        if not self.mlflow_uri:
            return False
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no calls to external hosts
        os.environ.setdefault("DO_NOT_TRACK", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "15")
        try:
            urllib.request.urlopen(self.mlflow_uri.rstrip("/") + "/health", timeout=3)
            return True
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[tracking] MLflow no responde en %s (%s): se registra solo en la BD",
                self.mlflow_uri, exc)
            return False

    def _mlflow(self, what: str, fn) -> None:
        if self._client is None or self.mlflow_run_id is None:
            return
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[tracking] MLflow: no se pudo %s (%s)", what, exc)

    # -------------------------------------------------------------- public
    def start(self) -> None:
        i = self.info
        self._db(
            """INSERT INTO RUN_FL (RUN_ID, CAMPAIGN, BLOCK, STRATEGY, VARIANT, SEED, STRESS_PROFILE,
                   MODEL_NAME, DATASET, DATA_SOURCE, FEDSBC_ENV, NUM_ROUNDS, GAMMA, LAMBDA,
                   ALPHA_WORK, PROXIMAL_MU, LOCAL_MOMENTUM, LOCAL_TIME_BUDGET_S, CALIBRATION_ROUNDS,
                   TARGET_ACCURACY, CONFIG, VERSIONS, GIT_COMMIT, DIRICHLET_ALPHA, DATASET_VERSION,
                   DATASET_SOURCE, STATUS)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                       %s, %s, %s, %s, %s, %s, %s, 'running')
               ON CONFLICT (RUN_ID) DO NOTHING""",
            (self.run_id, i.get("campaign") or None, i.get("block") or None, i.get("strategy"),
             i.get("variant"), i.get("seed"), i.get("stress_profile"), i.get("model_name"),
             i.get("dataset"), i.get("data_source"), i.get("fedsbc_env"), i.get("num_rounds"),
             i.get("gamma"), i.get("lambda"), i.get("alpha_work"), i.get("proximal_mu"),
             i.get("local_momentum"), i.get("local_time_budget_s"), i.get("calibration_rounds"),
             i.get("target_accuracy"), json.dumps(self.config, default=str),
             json.dumps(i.get("versions") or {}), i.get("git_commit") or None,
             i.get("dirichlet_alpha"), i.get("dataset_version"),
             json.dumps(i["dataset_source"], default=str) if i.get("dataset_source") else None))

        if not self._mlflow_ready():
            return
        try:
            import mlflow
            from mlflow.tracking import MlflowClient

            mlflow.set_tracking_uri(self.mlflow_uri)
            client = MlflowClient(self.mlflow_uri)
            exp = client.get_experiment_by_name(self.experiment)
            exp_id = exp.experiment_id if exp else client.create_experiment(self.experiment)
            tags = {k: str(v) for k, v in {
                "run_id": self.run_id, "campaign": i.get("campaign"), "block": i.get("block"),
                "strategy": i.get("strategy"), "seed": i.get("seed"),
                "stress_profile": i.get("stress_profile"), "model_name": i.get("model_name"),
                "dataset": i.get("dataset"), "fedsbc_env": i.get("fedsbc_env"),
                "dirichlet_alpha": i.get("dirichlet_alpha"),
                "git_commit": i.get("git_commit"),
            }.items() if v not in (None, "")}
            run = client.create_run(exp_id, run_name=self.run_id, tags=tags)
            self._client, self.mlflow_run_id = client, run.info.run_id
            from mlflow.entities import Param

            params = [Param(k[:250], str(v)[:500]) for k, v in sorted(self.config.items())]
            for start in range(0, len(params), 100):
                client.log_batch(self.mlflow_run_id, params=params[start:start + 100])
            self._db("UPDATE RUN_FL SET MLFLOW_RUN_ID = %s WHERE RUN_ID = %s",
                     (self.mlflow_run_id, self.run_id))
            log(INFO, "[tracking] MLflow: experimento '%s', corrida %s", self.experiment, self.mlflow_run_id)
        except Exception as exc:  # noqa: BLE001
            self._client = self.mlflow_run_id = None
            log(WARNING, "[tracking] MLflow: no se pudo crear la corrida (%s)", exc)

    def set_nodes(self, nodes: Dict[str, Any]) -> None:
        self.nodes.update(nodes)

    def log_round(self, server_round: int, metrics: Dict[str, Optional[float]],
                  node_rows: Optional[List[Dict[str, Any]]] = None) -> None:
        """Metrics of one round (after the central evaluation) and per node values."""
        # Round 0 is the initial model: logged to MLflow, not counted for convergence
        if server_round >= 1 and metrics.get("test_accuracy") is not None:
            self.acc_by_round[server_round] = float(metrics["test_accuracy"])
            self.time_to_round[server_round] = time.time() - self.started
        for r in node_rows or []:
            dev = r.get("device_label") or f"node{r.get('node_id')}"
            self.nodes.setdefault(dev, {})

        def send():
            from mlflow.entities import Metric

            now = int(time.time() * 1000)
            items = [Metric(k, float(v), now, server_round) for k, v in metrics.items() if v is not None]
            for r in node_rows or []:
                dev = r.get("device_label") or f"node{r.get('node_id')}"
                for key in ("weight_share", "health", "stress", "steps_done", "update_norm",
                            "cosine_to_agg", "loo_delta_loss", "loo_delta_acc", "freq_ratio",
                            "temp_max", "cpu_psi"):
                    if r.get(key) is not None:
                        items.append(Metric(f"node/{dev}/{key}", float(r[key]), now, server_round))
            for start in range(0, len(items), 900):
                self._client.log_batch(self.mlflow_run_id, metrics=items[start:start + 900])

        self._mlflow(f"registrar la ronda {server_round}", send)

    def end(self, status: str = "completed", model_version_id: Optional[int] = None,
            extra_files: Optional[List[str]] = None, notes: Optional[str] = None,
            model_files: Optional[List[str]] = None) -> Dict[str, Any]:
        """status: completed | failed | invalid (aborted to keep campaign runs paired)."""
        target = self.info.get("target_accuracy")
        hit = rounds_to_target(self.acc_by_round, target)
        summary = {
            "status": status,
            "duration_s": time.time() - self.started,
            "rounds_completed": max(self.acc_by_round) if self.acc_by_round else 0,
            "final_accuracy": final_accuracy(self.acc_by_round),
            "best_accuracy": max(self.acc_by_round.values()) if self.acc_by_round else None,
            "rounds_to_target": hit,
            "seconds_to_target": self.time_to_round.get(hit) if hit else None,
        }
        self._db(
            """UPDATE RUN_FL SET STATUS = %s, ENDED_AT_UTC = (NOW() AT TIME ZONE 'UTC'),
                   DURATION_S = %s, ROUNDS_COMPLETED = %s, FINAL_ACCURACY = %s, BEST_ACCURACY = %s,
                   ROUNDS_TO_TARGET = %s, SECONDS_TO_TARGET = %s, NODES = %s,
                   ID_MODEL_VERSION = COALESCE(%s, ID_MODEL_VERSION),
                   NOTES = COALESCE(%s, NOTES)
               WHERE RUN_ID = %s""",
            (status, summary["duration_s"], summary["rounds_completed"], summary["final_accuracy"],
             summary["best_accuracy"], summary["rounds_to_target"], summary["seconds_to_target"],
             json.dumps(self.nodes, default=str), model_version_id, notes, self.run_id))

        files = self.export(summary) + [f for f in (extra_files or []) if f and os.path.isfile(f)]

        def finish():
            from mlflow.entities import Metric

            now = int(time.time() * 1000)
            ms = [Metric(k, float(v), now, 0) for k, v in summary.items()
                  if isinstance(v, (int, float)) and v is not None]
            if ms:
                self._client.log_batch(self.mlflow_run_id, metrics=ms)
            for f in files:
                self._client.log_artifact(self.mlflow_run_id, f, artifact_path="export")
            for f in model_files or []:            # registered model, linked to this run (B1)
                if os.path.isfile(f):
                    self._client.log_artifact(self.mlflow_run_id, f, artifact_path="model")
            self._client.set_terminated(self.mlflow_run_id,
                                        status="FINISHED" if status == "completed" else "FAILED")

        self._mlflow("cerrar la corrida", finish)
        log(INFO, "[tracking] corrida %s: %s | precisión final %s | rondas al objetivo %s | export %s",
            self.run_id, status, _fmt(summary["final_accuracy"]), summary["rounds_to_target"] or "-",
            self.export_dir)
        return summary

    # -------------------------------------------------------------- export
    def export(self, summary: Dict[str, Any]) -> List[str]:
        """CSV files of this run under results/<campaign>/<run_id>/ (also sent to MLflow)."""
        files: List[str] = []
        try:
            self.export_dir.mkdir(parents=True, exist_ok=True)
            run_file = self.export_dir / "run.json"
            run_file.write_text(json.dumps({"run_id": self.run_id, "mlflow_run_id": self.mlflow_run_id,
                                            "info": self.info, "summary": summary, "nodes": self.nodes,
                                            "config": self.config}, indent=2, default=str))
            files.append(str(run_file))
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[tracking] no se pudo escribir %s (%s)", self.export_dir, exc)
            return files
        conn = self._connect()
        if conn is None:
            return files
        queries = {
            "rounds.csv": ("SELECT r.* FROM ROUND_FL r WHERE r.RUN_ID = %s ORDER BY r.ROUND_NUMBER", True),
            "updates.csv": ("""SELECT r.ROUND_NUMBER, u.* FROM UPDATES_FL u JOIN ROUND_FL r ON r.ID = u.ID_ROUND_FL
                               WHERE r.RUN_ID = %s ORDER BY r.ROUND_NUMBER, u.DEVICE_LABEL""", True),
            "stress_events.csv": ("SELECT * FROM STRESS_EVENT WHERE RUN_ID = %s ORDER BY STARTED_AT_UTC", True),
        }
        try:
            for name, (sql, _) in queries.items():
                with conn.cursor() as cur:
                    cur.execute(sql, (self.run_id,))
                    cols = [d.name.lower() for d in cur.description]
                    rows = cur.fetchall()
                path = self.export_dir / name
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(cols)
                    w.writerows([[json.dumps(v) if isinstance(v, (dict, list)) else v for v in row]
                                 for row in rows])
                files.append(str(path))
        except Exception as exc:  # noqa: BLE001
            conn.rollback()
            log(WARNING, "[tracking] exportación incompleta (%s)", exc)
        finally:
            conn.close()
        return files


def _fmt(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.4f}"
