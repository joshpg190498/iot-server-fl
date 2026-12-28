"""fl_edge.client_app — ClientApp de Flower (corre en cada SuperNode / SBC).

Recibe el modelo global, entrena con los datos locales y devuelve los pesos
actualizados junto con `num-examples` y los timestamps de inicio/fin del
entrenamiento. Esos timestamps son la semilla de la telemetría: en la
contribución (estrategia por telemetría) permiten cruzar la ventana de
entrenamiento de cada nodo con sus métricas de hardware.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np

# --- Imports defensivos (la organización de módulos varió entre versiones) ---
try:
    from flwr.clientapp import ClientApp
except ImportError:  # pragma: no cover
    from flwr.client import ClientApp

try:
    from flwr.app import ConfigRecord, Context, Message, MetricRecord, RecordDict
except ImportError:  # pragma: no cover
    from flwr.common import ConfigRecord, Context, Message, MetricRecord, RecordDict

from fl_edge.preflight import check_cpu
from fl_edge.records import arrayrecord_to_ndarrays, ndarrays_to_arrayrecord
from fl_edge.task import (
    build_model,
    get_weights,
    load_local_data,
    load_partition,
    set_weights,
    train_local,
)

# Falla claro si el CPU no cumple requisitos (p.ej. sin AVX en x86).
check_cpu()

app = ClientApp()


def label_stats(y) -> tuple:
    """Class counts and normalized label entropy (0 = one class, 1 = uniform).

    Saved per node and round: it shows how non-IID each node's data is."""
    y = np.asarray(y).reshape(-1)
    if y.size == 0:
        return {}, 0.0
    labels, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    entropy = float(-(p * np.log(p)).sum())
    k = len(labels)
    norm = entropy / math.log(k) if k > 1 else 0.0
    return {str(int(c)): int(n) for c, n in zip(labels, counts)}, norm


# Experiments only (iot-device-background/experiments/workload): when a run starts,
# tell the local workload service, so its demand peaks are counted from the start of
# the run and every strategy meets them at the same minutes. Local file, no new
# channel; it does nothing on devices without the experiment (folder missing).
WORKLOAD_ANCHOR = "/opt/fedsbc/var/workload/anchor.json"


def _anchor_workload(run_id) -> None:
    folder = os.path.dirname(WORKLOAD_ANCHOR)
    if not os.path.isdir(folder):
        return
    try:
        tmp = WORKLOAD_ANCHOR + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"run_id": str(run_id), "t": time.time()}, f)
        os.replace(tmp, WORKLOAD_ANCHOR)
    except OSError:
        pass   # the experiment must never break the training


@app.train()
def train(msg: Message, context: Context) -> Message:
    t_received = time.time()  # client setup time = training start - this
    # Data source, decided by the server (FEDSBC_ENV, see server_app):
    #   "partition": slice of a public dataset (experiments). The partition comes
    #                in the message (fl_edge.partitions); the node config is only
    #                a fallback for the simulation engine.
    #   "local":     the device's own data in $MODELS_DIR/<model>/data/*.npz
    train_cfg = msg.content["config"]
    data_source = str(train_cfg.get("data-source", "partition"))
    model_name = str(train_cfg.get("model-name", "fashion-cnn"))
    partition_id = -1  # -1 = the device's own data
    if data_source == "partition":
        if "partition-id" in train_cfg:
            partition_id = int(train_cfg["partition-id"])
            num_partitions = int(train_cfg["num-partitions"])
        else:
            partition_id = int(context.node_config["partition-id"])
            num_partitions = int(context.node_config["num-partitions"])
    # Identidad del SBC en la plataforma (ID_DEVICE). Permite al servidor cruzar la
    # ventana de entrenamiento con la telemetría. Vacío = nodo sin telemetría (neutral).
    device_id = str(context.node_config.get("device-id", ""))

    # Config del run (definida en pyproject [tool.flwr.app.config])
    dataset = str(context.run_config["dataset"])
    local_epochs = int(context.run_config["local-epochs"])
    batch_size = int(context.run_config["batch-size"])
    lr = float(context.run_config["learning-rate"])
    # Presupuesto de tiempo del entrenamiento local (0 = sin presupuesto)
    # Comes from the server (.env or run config) in the training message
    time_budget_s = float(msg.content["config"].get(
        "local-time-budget-s", context.run_config.get("local-time-budget-s", 0.0) or 0.0))

    # Training data of this node. If a device has no local data, the error goes
    # back to the server as a failed reply and the node is left out of the round.
    # Seeds: the run seed fixes the partition and, with the round and the partition,
    # the batch order of this node (paired comparison between strategies)
    run_seed = int(train_cfg.get("seed", 42))
    server_round = int(train_cfg.get("server-round", 0))
    if server_round == 1:
        _anchor_workload(msg.metadata.run_id)
    alpha = float(train_cfg.get("dirichlet-alpha", 0.0))
    if data_source == "local":
        data = load_local_data(os.environ.get("MODELS_DIR", "/opt/fedsbc/models"), model_name, dataset)
    elif "data-key" in train_cfg:
        # Served dataset (HAR, ...): this node's partition, made by the server for this
        # run, downloaded through the artifact gateway with the device certificate
        from fl_edge.fetch import fetch_dataset

        path = fetch_dataset(str(train_cfg["data-key"]), str(train_cfg["data-sha256"]))
        with np.load(path) as npz:
            data = (npz["x"].astype("float32"), npz["y"].astype("int64"))
    else:
        data = load_partition(partition_id, num_partitions, dataset=dataset,
                              alpha=alpha if alpha > 0 else None, seed=run_seed)

    # Modelo con los pesos globales entrantes
    model = build_model(dataset, lr=lr)
    global_ndarrays = arrayrecord_to_ndarrays(msg.content["arrays"])
    set_weights(model, global_ndarrays)

    # Local optimizer settings sent by the server: momentum (FedNova normalizes with
    # the same value) and the FedProx proximal term (0 for every other strategy)
    train_cfg = msg.content["config"]
    momentum = float(train_cfg.get("local-momentum", 0.9))
    proximal_mu = float(train_cfg.get("proximal-mu", 0.0))

    class_counts, entropy = label_stats(data[1])

    # Entrenamiento local, capturando la ventana temporal (para telemetría)
    t_start = time.time()
    n_examples, metrics = train_local(
        model, data, epochs=local_epochs, batch_size=batch_size, lr=lr,
        momentum=momentum, time_budget_s=time_budget_s, proximal_mu=proximal_mu,
        seed=run_seed * 100003 + server_round * 101 + max(partition_id, 0),
    )
    t_end = time.time()

    # Respuesta: pesos + métricas (trabajo y ventana) + identidad del nodo.
    # Todas las respuestas llevan las MISMAS claves (Flower lo valida al agregar).
    reply = RecordDict(
        {
            "arrays": ndarrays_to_arrayrecord(get_weights(model)),
            "metrics": MetricRecord(
                {
                    "num-examples": n_examples,
                    "train_loss": metrics["train_loss"],
                    "train_accuracy": metrics["train_accuracy"],
                    "steps-done": int(metrics["steps_done"]),
                    "steps-planned": int(metrics["steps_planned"]),
                    "train_started_unix": t_start,
                    "train_ended_unix": t_end,
                    # What this client really used (the thesis logs it per round)
                    "msg_received_unix": t_received,
                    "momentum-used": momentum,
                    "proximal-mu-used": proximal_mu,
                    "time-budget-s-used": time_budget_s,
                    "partition-id": partition_id,
                    "label-entropy": entropy,
                }
            ),
            "node-info": ConfigRecord({"device-id": device_id,
                                       "class-counts": json.dumps(class_counts)}),
        }
    )
    return Message(content=reply, reply_to=msg)


@app.query()
def query(msg: Message, context: Context) -> Message:
    """Answer the server's discovery: which device is this node (ID_DEVICE).

    The server uses it to assign the data partitions (fl_edge.partitions).
    """
    device_id = str(context.node_config.get("device-id", ""))
    return Message(
        content=RecordDict({"node-info": ConfigRecord({"device-id": device_id})}),
        reply_to=msg,
    )
