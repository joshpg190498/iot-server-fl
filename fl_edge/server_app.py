"""fl_edge.server_app — ServerApp de Flower (orquesta las rondas en el servidor).

Inicializa el modelo global, ejecuta las rondas FedAvg, evalúa de forma
centralizada tras cada ronda (sobre test Y sobre un subconjunto de train, para
poder graficar curvas de aprendizaje y detectar sobreajuste), exporta el modelo
global a .tflite por ronda y registra las métricas en CSV.

[registro] Al terminar el entrenamiento, el modelo global FINAL se registra
como una nueva versión en MODEL / MODEL_VERSION (con sus métricas) y se copia a
artifacts/, quedando listo para desplegar en los SBC. Un fallo del registro
nunca aborta el entrenamiento. Config opcional en [tool.flwr.app.config]:
    model-name     = "fashion-cnn"   (nombre del modelo en el registro)
    register-model = true            (false para simulaciones sin BD)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from fl_edge.preflight import check_cpu

# Falla claro si el CPU no cumple requisitos (p.ej. sin AVX en x86).
check_cpu()

# --- Imports defensivos (organización de módulos según versión de Flower) ---
try:
    from flwr.app import ConfigRecord, Context, MetricRecord
except ImportError:  # pragma: no cover
    from flwr.common import ConfigRecord, Context, MetricRecord

try:
    from flwr.serverapp import Grid, ServerApp
except ImportError:  # pragma: no cover
    from flwr.server import Grid, ServerApp

from fl_edge import settings  # platform settings: .env on the server, run config per run
from fl_edge.metrics import RoundCSVLogger
from fl_edge.partitions import (  # partitions assigned by the server
    assign_partitions,
    attach_partitions,
    discover_nodes,
    format_assignment,
)
from fl_edge.records import arrayrecord_to_ndarrays, ndarrays_to_arrayrecord
from fl_edge.registry.models import try_register_version  # [registro]
from fl_edge.strategies.registry import get_strategy, is_platform_strategy
from fl_edge.strategy import RunAborted
from fl_edge.tracking import RunTracker, git_commit, versions
from fl_edge.task import (
    DATASET_META,
    build_model,
    evaluate,
    export_tflite,
    load_centralized_testset,
    load_centralized_trainset,
    is_served,
    load_validation_set,
    save_keras,
    set_weights,
)

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    run = context.run_config
    num_rounds = int(run["num-server-rounds"])
    fraction_train = float(run["fraction-train"])
    min_nodes = int(run["min-train-nodes"])
    timeout = float(run["round-timeout-seconds"])
    dataset = str(run["dataset"])
    strategy_name = str(run["strategy"])
    gamma = settings.get(run, "gamma")
    lr = float(run["learning-rate"])
    # [registro] opcionales: si no están en pyproject se usan estos valores
    model_name = str(run.get("model-name", "fashion-cnn"))
    register_model = _as_bool(run.get("register-model", True)) and _as_bool(
        os.getenv("FL_REGISTER_MODEL", "true")
    )

    # [registro] estado de la última ronda (para registrar el modelo final)
    last = {"round": 0, "tflite": None, "keras": None, "metrics": {}}

    # 1) Modelo global inicial -> ArrayRecord inicial. The run seed fixes the initial
    #    weights: every strategy with the same seed starts from the same model.
    seed = int(run.get("seed", 0) or 0)
    alpha = float(settings.get(run, "dirichlet-alpha"))
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    model = build_model(dataset, lr=lr)
    initial_arrays = ndarrays_to_arrayrecord(model.get_weights())

    # 2) Conjuntos para evaluacion centralizada por ronda
    testset = load_centralized_testset(dataset)
    trainset_eval = load_centralized_trainset(dataset, max_samples=5000)
    # Server validation set for the leave-one-out quality of each update (A3). A
    # separate model instance, so it never touches the global model of the round.
    loo_fn = None
    if settings.get(run, "leave-one-out"):
        valset = load_validation_set(dataset)
        loo_model = build_model(dataset, lr=lr)

        def _loo(arrays):
            set_weights(loo_model, arrayrecord_to_ndarrays(arrays))
            return evaluate(loo_model, valset)

        loo_fn = _loo

    # 3) Logger de metricas por ronda (curvas de aprendizaje + sobreajuste)
    run_label = time.strftime("%Y%m%d-%H%M%S")
    csv_path = f"results/metrics_{strategy_name}_{run_label}.csv"
    metrics_logger = RoundCSVLogger(csv_path)

    # 4) Evaluacion centralizada: tras cada ronda, sobre train y test.
    def global_evaluate(server_round: int, arrays) -> "MetricRecord":
        t_eval = time.time()
        set_weights(model, arrayrecord_to_ndarrays(arrays))
        test_loss, test_acc = evaluate(model, testset)
        train_loss, train_acc = evaluate(model, trainset_eval)
        gap = train_acc - test_acc
        evaluation_s = time.time() - t_eval

        metrics_logger.log(
            strategy=strategy_name,
            gamma=gamma,
            server_round=server_round,
            train_loss=train_loss,
            train_accuracy=train_acc,
            test_loss=test_loss,
            test_accuracy=test_acc,
        )

        # Export del modelo global de la ronda (.tflite + checkpoint Keras).
        # [registro] se guarda la ruta de la última ronda; ronda 0 = modelo inicial
        last["round"] = server_round
        last["tflite"] = last["keras"] = None
        last["metrics"] = {
            "test_accuracy": float(test_acc),
            "test_loss": float(test_loss),
            "train_accuracy": float(train_acc),
            "train_loss": float(train_loss),
        }
        try:
            path = export_tflite(model, server_round)
            keras_path = save_keras(model, server_round)
            last["tflite"] = _existing_path(path)
            last["keras"] = _existing_path(keras_path)
            export_note = f"-> {path}"
        except Exception as exc:  # noqa: BLE001
            export_note = f"(export fallo: {exc})"

        # Round record (ROUND_FL) and run tracking (RUN_FL + MLflow): central metrics,
        # timings (H5) and per node values of the round
        info = getattr(strategy, "round_info", {}).get(server_round, {})
        t_sent = getattr(strategy, "_t_sent", {}).get(server_round)
        round_s = (time.time() - t_sent) if t_sent else None
        reached = bool(target_accuracy) and float(test_acc) >= target_accuracy
        if hasattr(strategy, "record_central"):
            strategy.record_central(server_round, float(test_acc), float(test_loss), extra={
                "train_accuracy": float(train_acc), "train_loss": float(train_loss), "gap": float(gap),
                "evaluation_s": evaluation_s, "round_duration_s": round_s,
                "reached_target": reached if server_round >= 1 else None,
            })
        tracker.log_round(server_round, {
            "test_accuracy": float(test_acc), "test_loss": float(test_loss),
            "train_accuracy": float(train_acc), "train_loss": float(train_loss),
            "generalization_gap": float(gap), "evaluation_s": evaluation_s,
            "round_duration_s": round_s, "train_phase_s": info.get("train_phase_s"),
            "telemetry_query_ms": info.get("telemetry_query_ms"), "health_ms": info.get("health_ms"),
            "aggregation_ms": info.get("aggregation_ms"), "participants": info.get("participants"),
            "failures": info.get("failures"),
        }, getattr(strategy, "last_round", None) if server_round >= 1 else None)

        print(
            f"[server] ronda {server_round}  test_acc={test_acc:.4f}  "
            f"train_acc={train_acc:.4f}  sobreajuste(gap)={gap:+.4f}  "
            f"test_loss={test_loss:.4f}  {export_note}"
        )
        return MetricRecord({"central_loss": test_loss, "central_accuracy": test_acc})

    # 5) Estrategia via registry
    run_id = f"{strategy_name}-{run_label}"
    target_accuracy = settings.get(run, "target-accuracy")
    strategy_cfg = dict(
        fraction_train=fraction_train,
        fraction_evaluate=0.0,        # M0/M1: solo evaluacion centralizada
        min_train_nodes=min_nodes,
        min_available_nodes=min_nodes,
    )
    if is_platform_strategy(strategy_name):
        # [telemetría] parámetros de la fórmula y del entrenamiento local: .env del
        # servidor o --run-config. Las líneas base fuerzan gamma = 0 (registry).
        missing_stress = settings.get(run, "telemetry-missing-hw-stress")
        strategy_cfg.update(
            gamma=gamma,
            lam=settings.get(run, "lambda"),
            alpha=settings.get(run, "alpha-work"),
            health_overrides={"missing_hw_stress": None if missing_stress < 0 else missing_stress},
            model_name=model_name,
            run_id=run_id,
            telemetry_grace_s=settings.get(run, "telemetry-grace-s"),
            telemetry_max_age_s=settings.get(run, "telemetry-max-age-s"),
            persist=settings.get(run, "persist-rounds"),
            calibration_rounds=settings.get(run, "calibration-rounds"),
            reuse_baseline=settings.get(run, "reuse-baseline"),
            proximal_mu=settings.get(run, "proximal-mu"),
            local_momentum=settings.get(run, "local-momentum"),
        )
    strategy = get_strategy(strategy_name, **strategy_cfg)
    strategy.loo_fn = loo_fn
    strategy.abort_on_failure = bool(settings.get(run, "abort-on-failure"))
    # Effective values: baselines force gamma = 0, only fedprox keeps mu (logs and registry)
    gamma = float(getattr(strategy, "gamma", 0.0))
    proximal_mu = float(getattr(strategy, "proximal_mu", 0.0))

    # 5b) Data source. FEDSBC_ENV on the server decides it for all devices:
    #       dev  -> "partition": each node trains on a slice of a public dataset
    #       prod -> "local":     each node trains on its own data
    #     The run config key "data-source" can override it for one run.
    fedsbc_env = os.getenv("FEDSBC_ENV", "dev").strip().lower()
    if fedsbc_env not in ("dev", "prod"):
        raise ValueError(f"FEDSBC_ENV debe ser 'dev' o 'prod' (ahora: '{fedsbc_env}')")
    data_source = settings.get(run, "data-source").strip() or (
        "local" if fedsbc_env == "prod" else "partition"
    )
    if data_source not in ("partition", "local"):
        raise ValueError(f"data-source debe ser 'partition' o 'local' (ahora: '{data_source}')")
    print(f"[server] entorno={fedsbc_env} | origen de datos={data_source}")

    # 5c) Partitions (only with public datasets): the server asks each node for its
    #     device-id and gives partition 0..N-1 in device-id order (reproducible).
    #     num-partitions = 0 means one partition per connected node.
    if data_source == "partition":
        print(f"[server] esperando {min_nodes} nodos para asignar particiones...")
        node_devices = discover_nodes(grid, min_nodes=min_nodes, timeout_s=timeout)
        expected = {d.strip() for d in settings.get(run, "expected-devices").split(",") if d.strip()}
        if expected and set(node_devices.values()) != expected:
            # Campaign runs must always use the same devices (paired comparison)
            raise RuntimeError(
                f"equipos conectados {sorted(d or '?' for d in node_devices.values())} "
                f"!= esperados {sorted(expected)}")
        num_partitions = settings.get(run, "num-partitions") or len(node_devices)
        assignment = assign_partitions(node_devices, num_partitions)
        node_partitions = {dev or f"node{nid}": {"node_id": str(nid), "partition": assignment.get(nid)}
                           for nid, dev in node_devices.items()}
        extra = None
        if is_served(dataset):
            # Served dataset (Kaggle, prepared in S3): the server makes this run's
            # Dirichlet split with the run seed and uploads one file per device; each
            # device downloads ONLY its own file through the artifact gateway (OT/IT).
            from fl_edge.datasets.partition import make_run_partitions

            ordered = sorted(assignment, key=assignment.get)
            devices = [node_devices.get(nid) or f"node{nid}" for nid in ordered]
            x_tr, y_tr = load_centralized_trainset(dataset, max_samples=0)
            parts = make_run_partitions(x_tr, y_tr, devices, alpha, seed, run_id,
                                        num_classes=DATASET_META[dataset]["classes"])
            extra = {nid: {"data-key": parts[dev]["key"], "data-sha256": parts[dev]["sha256"]}
                     for nid, dev in zip(ordered, devices)}
            for dev, p in parts.items():
                node_partitions.setdefault(dev, {}).update(p)
                print(f"[data]   {dev}: {p['samples']} muestras, clases {p['class_counts']}")
        attach_partitions(strategy, assignment, num_partitions, extra=extra)
        print(format_assignment(node_devices, assignment, num_partitions))
    else:
        node_partitions = {}

    # 6) Config de entrenamiento enviada a los clientes
    train_config = ConfigRecord(
        {
            "local-epochs": int(run["local-epochs"]),
            "batch-size": int(run["batch-size"]),
            "learning-rate": lr,
            "data-source": data_source,
            "model-name": model_name,
            "local-time-budget-s": settings.get(run, "local-time-budget-s"),
            # Seeds (paired runs): fixes the client batch order and the Dirichlet split
            # of keras datasets; served datasets are already split by the server
            "seed": seed,
            "dirichlet-alpha": alpha,
        }
    )

    print(
        f"[server] estrategia={strategy_name} | rondas={num_rounds} | "
        f"min_nodes={min_nodes} | dataset={dataset} | gamma={gamma} | mu={proximal_mu}"
    )
    print(f"[server] metricas por ronda -> {csv_path}")
    print("[config] configuración de la corrida (valor y origen):")
    print(settings.describe(run))

    # 6b) Run tracking: RUN_FL + MLflow + export to results/<campaign>/<run_id>/
    effective = {k: run[k] for k in run if k not in settings.SETTINGS}
    effective.update({k: settings.get(run, k) for k in settings.SETTINGS})
    effective.update({"gamma": gamma, "proximal-mu": proximal_mu, "fedsbc-env": fedsbc_env,
                      "data-source": data_source, "model-name": model_name, "run-id": run_id})
    tracker = RunTracker(run_id, {
        "campaign": settings.get(run, "campaign"), "block": settings.get(run, "block"),
        "strategy": strategy_name, "variant": getattr(getattr(strategy, "health_cfg", None), "variant", None),
        "seed": int(run.get("seed", 0) or 0), "stress_profile": settings.get(run, "stress-profile"),
        "model_name": model_name, "dataset": dataset, "data_source": data_source,
        "fedsbc_env": fedsbc_env, "num_rounds": num_rounds, "gamma": gamma,
        "lambda": settings.get(run, "lambda"), "alpha_work": settings.get(run, "alpha-work"),
        "proximal_mu": proximal_mu, "local_momentum": settings.get(run, "local-momentum"),
        "local_time_budget_s": settings.get(run, "local-time-budget-s"),
        "calibration_rounds": settings.get(run, "calibration-rounds"),
        "target_accuracy": target_accuracy, "versions": versions(), "git_commit": git_commit(),
        "dirichlet_alpha": alpha, **_dataset_info(dataset),
    }, effective, experiment=settings.get(run, "mlflow-experiment"))
    tracker.start()
    tracker.set_nodes(node_partitions)

    # 7) Ejecutar el aprendizaje federado
    try:
        strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            num_rounds=num_rounds,
            timeout=timeout,
            train_config=train_config,
            evaluate_fn=global_evaluate,
        )
    except RunAborted as exc:
        # Campaign run that lost a node: not comparable, the campaign runner repeats it
        print(f"[server] corrida abortada: {exc}; queda como 'invalid'")
        tracker.end("invalid", extra_files=[csv_path], notes=f"abortada: {exc}")
        return
    except BaseException as exc:
        tracker.end("failed", extra_files=[csv_path], notes=f"{type(exc).__name__}: {exc}"[:500])
        raise

    # A run where no node delivered an update did not train anything: never register
    # that model or count the run as completed (it would pollute the campaign results)
    trained_rounds = sum(1 for i in getattr(strategy, "round_info", {}).values()
                         if (i.get("participants") or 0) > 0)
    if hasattr(strategy, "round_info") and trained_rounds == 0:
        print("[server] ERROR: ningún nodo entregó actualizaciones en ninguna ronda; "
              "la corrida se marca como fallida y no se registra el modelo")
        tracker.end("failed", extra_files=[csv_path])
        return

    print("[server] entrenamiento federado completo")
    print(f"[server] curvas de aprendizaje guardadas en {csv_path}")

    # 8) [registro] Registrar el modelo global final como nueva versión
    if not register_model:
        print("[registry] registro desactivado (register-model=false); no se versiona el modelo")
        tracker.end("completed", extra_files=[csv_path])
        return
    if last["round"] < 1:
        print("[registry] AVISO: no se completó ninguna ronda; no se registra el modelo")
        tracker.end("failed", extra_files=[csv_path])
        return
    try:
        num_params = int(model.count_params())
    except Exception:  # noqa: BLE001
        num_params = None
    metrics = {**last["metrics"], **_per_class(model, testset, dataset), "round": last["round"]}
    registered = try_register_version(
        model_name=model_name,
        tflite_path=last["tflite"],
        keras_path=last["keras"],
        num_params=num_params,
        metrics=metrics,
        task_type="classification",
        card=_card_extra(run, dataset, strategy_name, gamma, num_rounds, last["round"], lr, seed),
        run_id=run_id,
        mlflow_run_id=tracker.mlflow_run_id,
    )
    tracker.end("completed", model_version_id=(registered or {}).get("id_model_version"),
                extra_files=[csv_path],
                model_files=[f for f in (last["tflite"], last["keras"]) if f] if registered else None)


def _dataset_classes(dataset: str) -> list:
    if is_served(dataset):
        from fl_edge.datasets.registry import SPECS

        return list(SPECS[dataset].classes)
    return []


def _per_class(model, testset, dataset: str) -> dict:
    """Recall of every class on the test set (model card and web). Empty on error."""
    try:
        import numpy as np

        x, y = testset
        y = np.asarray(y)
        y = y.argmax(axis=1) if y.ndim > 1 else y.reshape(-1)
        pred = model.predict(x, verbose=0).argmax(axis=1)
        names = _dataset_classes(dataset) or [str(c) for c in range(int(max(y.max(), pred.max())) + 1)]
        recall = {names[c]: float((pred[y == c] == c).mean()) for c in range(len(names)) if (y == c).any()}
        return {"per_class_recall": recall}
    except Exception as exc:  # noqa: BLE001
        print(f"[registry] AVISO: sin métricas por clase ({exc})")
        return {}


def _card_extra(run, dataset: str, strategy_name: str, gamma, num_rounds: int, rounds_done: int,
                lr: float, seed: int) -> dict:
    """Model card fields known by the server: labels, dataset, framework and lineage."""
    import tensorflow as tf

    info = _dataset_info(dataset)
    return {
        "labels": _dataset_classes(dataset),
        "framework": {"name": "tensorflow", "version": tf.__version__, "runtime": "tflite"},
        "dataset": {"name": dataset, "version": info.get("dataset_version"),
                    "source": (info.get("dataset_source") or {}).get("source"),
                    "license": (info.get("dataset_source") or {}).get("license"),
                    "citation": (info.get("dataset_source") or {}).get("citation")},
        "lineage": {"strategy": strategy_name, "gamma": gamma, "rounds": rounds_done,
                    "rounds_planned": num_rounds, "seed": seed, "learning_rate": lr,
                    "local_epochs": int(run["local-epochs"]),
                    "campaign": settings.get(run, "campaign") or None,
                    "block": settings.get(run, "block") or None,
                    "dirichlet_alpha": settings.get(run, "dirichlet-alpha"),
                    "git_commit": git_commit()},
    }


def _dataset_info(dataset: str) -> dict:
    """Provenance of a served dataset (Kaggle handle, files sha256, split) for RUN_FL."""
    if not is_served(dataset):
        return {"dataset_version": "keras"}
    from fl_edge.datasets.registry import load

    meta = load(dataset).meta
    return {"dataset_version": meta.get("version"),
            "dataset_source": {k: meta.get(k) for k in ("source", "split", "sha256", "citation", "license")}}


def _as_bool(value) -> bool:
    """Acepta true/false de pyproject (bool) o de variables de entorno (str)."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


def _existing_path(value) -> str | None:
    """Ruta absoluta si `value` es un archivo existente; si no, None."""
    if not value:
        return None
    p = Path(str(value))
    return str(p.resolve()) if p.is_file() else None