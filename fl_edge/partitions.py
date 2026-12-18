"""fl_edge.partitions — the server assigns the data partition of each node.

In the experiments the nodes have no data of their own: each one takes a slice of
a public dataset. Before this module, each device had to declare PARTITION_ID and
NUM_PARTITIONS in its .env, and a mistake (two nodes with the same partition, or a
different total) went unnoticed.

Now the server does it once, before round 1:
  1. discover_nodes(): sends a "query" message to every connected node and reads
     its device-id (ID_DEVICE of the platform).
  2. assign_partitions(): sorts the nodes by device-id and gives partition 0, 1, 2...
     Same set of devices + same seed => same split (reproducible).
  3. attach_partitions(): each training message carries its own "partition-id"
     and "num-partitions" in the config record.

A node that connects after the assignment is not trained in this run (it would
need a partition that does not exist).
"""

from __future__ import annotations

import time
from typing import Dict, Iterable, Optional

NODE_INFO_KEY = "node-info"
DEVICE_ID_KEY = "device-id"


def assign_partitions(
    node_devices: Dict[int, str], num_partitions: int = 0
) -> Dict[int, int]:
    """Map Flower node id -> partition id.

    Nodes are sorted by device-id; nodes without device-id go last, sorted by
    node id. num_partitions = 0 means "one partition per node".
    """
    if not node_devices:
        raise ValueError("no hay nodos para asignar particiones")
    ordered = sorted(
        node_devices.items(),
        key=lambda item: (item[1] == "", item[1], item[0]),
    )
    total = num_partitions or len(ordered)
    if total < len(ordered):
        raise ValueError(
            f"num-partitions={total} es menor que la cantidad de nodos ({len(ordered)})"
        )
    return {node_id: index for index, (node_id, _) in enumerate(ordered)}


def format_assignment(
    node_devices: Dict[int, str], assignment: Dict[int, int], num_partitions: int
) -> str:
    """One line per node, ordered by partition (for the server log)."""
    lines = []
    for node_id, part in sorted(assignment.items(), key=lambda item: item[1]):
        device = node_devices.get(node_id) or f"(sin device-id, nodo {node_id})"
        lines.append(f"[server]   partición {part} de {num_partitions} -> {device}")
    return "\n".join(lines)


def discover_nodes(grid, min_nodes: int, timeout_s: float, poll_s: float = 2.0) -> Dict[int, str]:
    """Wait for min_nodes connected nodes and ask each one for its device-id.

    Returns {node_id: device_id}. A node that does not answer in time keeps an
    empty device-id (it still gets a partition).
    """
    from flwr.app import ConfigRecord, Message, MessageType, RecordDict

    deadline = time.time() + timeout_s
    node_ids = list(grid.get_node_ids())
    while len(node_ids) < min_nodes:
        if time.time() > deadline:
            raise TimeoutError(
                f"solo hay {len(node_ids)} nodos conectados y se necesitan {min_nodes}"
            )
        time.sleep(poll_s)
        node_ids = list(grid.get_node_ids())

    messages = [
        Message(
            content=RecordDict({"config": ConfigRecord({})}),
            dst_node_id=node_id,
            message_type=MessageType.QUERY,
        )
        for node_id in node_ids
    ]
    node_devices: Dict[int, str] = {node_id: "" for node_id in node_ids}
    remaining = max(deadline - time.time(), 30.0)
    for reply in grid.send_and_receive(messages, timeout=remaining):
        if reply.has_error():
            continue
        info = reply.content.get(NODE_INFO_KEY)
        if info is not None:
            node_devices[reply.metadata.src_node_id] = str(info.get(DEVICE_ID_KEY, ""))
    return node_devices


def attach_partitions(strategy, assignment: Dict[int, int], num_partitions: int,
                      extra: Optional[Dict[int, Dict]] = None) -> None:
    """Make strategy.configure_train add the partition of each node to its message.

    Works with any Flower strategy (FedAvg, the telemetry strategy, FedNova...):
    it wraps the configure_train of this instance. Each message gets its own
    config record, because the strategy builds all messages with the same one.
    extra: optional {node_id: {key: value}} added only to that node's config
    (served datasets: data-key and data-sha256 of its partition file).
    """
    from flwr.app import ConfigRecord, Message, RecordDict

    original = strategy.configure_train
    arrays_key = getattr(strategy, "arrayrecord_key", "arrays")
    config_key = getattr(strategy, "configrecord_key", "config")
    warned: set[int] = set()

    def configure_train(server_round, arrays, config, grid) -> Iterable:
        out = []
        for msg in original(server_round, arrays, config, grid):
            node_id = msg.metadata.dst_node_id
            part: Optional[int] = assignment.get(node_id)
            if part is None:
                if node_id not in warned:
                    warned.add(node_id)
                    print(f"[server] AVISO: nodo {node_id} conectado después de asignar "
                          "particiones; no entrena en esta corrida")
                continue
            node_config = ConfigRecord(dict(msg.content[config_key]))
            node_config["partition-id"] = part
            node_config["num-partitions"] = num_partitions
            for key, value in (extra or {}).get(node_id, {}).items():
                node_config[key] = value
            out.append(
                Message(
                    content=RecordDict(
                        {arrays_key: msg.content[arrays_key], config_key: node_config}
                    ),
                    dst_node_id=node_id,
                    message_type=msg.metadata.message_type,
                )
            )
        return out

    strategy.configure_train = configure_train
