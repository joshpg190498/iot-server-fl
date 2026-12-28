"""Estrategia de agregación consciente de la salud del hardware (contribución).

TelemetryWeightedFedAvg hereda FedAvg (Flower 1.36, Message API) y cambia SOLO el
peso de cada actualización en `aggregate_train`:

    FedAvg:     w_{t+1} = Σ_k (n_k / Σ n_j) · w_k
    Propuesta:  w_{t+1} = Σ_k (ω_k / Σ ω_j) · w_k,   ω_k = n_k · h_k^γ

donde h_k sale de la telemetría del dispositivo en su ventana de entrenamiento
(ver fl_edge/aggregation/health.py). Con γ = 0 el resultado es idéntico a FedAvg,
y además queda registrada la telemetría de cada nodo: por eso el baseline de los
experimentos se corre como `telemetry_*` con γ = 0 (misma matemática que FedAvg,
mismo registro).

El cliente debe enviar en su respuesta:
    MetricRecord 'metrics': num-examples, steps-done, steps-planned,
                            train_started_unix, train_ended_unix, ...
    ConfigRecord 'node-info': device-id   (identidad del SBC en la plataforma)

Robustez: si la BD no responde o un nodo no tiene telemetría, su componente de
hardware queda neutral; un fallo de telemetría o de registro NUNCA impide agregar.
"""

from __future__ import annotations

import time
from logging import INFO, WARNING
from typing import Any, Dict, Iterable, List, Optional

try:
    from flwr.serverapp.strategy import FedAvg
    from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords
except ImportError:  # pragma: no cover
    from flwr.server.strategy import FedAvg
    from flwr.server.strategy.strategy_utils import aggregate_arrayrecords

try:
    from flwr.common.logger import log
except ImportError:  # pragma: no cover
    import logging

    def log(level, msg, *args):  # type: ignore[no-redef]
        logging.getLogger("flwr").log(level, msg, *args)

from dataclasses import replace

from fl_edge.aggregation.baseline import Baseline, Calibration, thermal_range
from fl_edge.aggregation.health import HealthConfig, NodeInput, compute_weights

WEIGHT_KEY = "fl-weight"  # clave temporal con ω_k (se quita tras agregar)
NODE_INFO_KEY = "node-info"


class RunAborted(RuntimeError):
    """A node failed in a run that must keep the same nodes in every round (campaign
    runs: the comparison between strategies is paired). The ServerApp stops the run
    and marks it invalid so the campaign runner repeats it."""


class TelemetryWeightedFedAvg(FedAvg):
    def __init__(
        self,
        *args,
        gamma: float = 0.0,
        variant: str = "combined",
        lam: float = 2.0,
        alpha: float = 0.5,
        health_overrides: Optional[Dict[str, Any]] = None,
        db_url: Optional[str] = None,
        model_name: str = "fashion-cnn",
        run_id: Optional[str] = None,
        strategy_name: str = "telemetry_weighted",
        telemetry_grace_s: float = 5.0,
        telemetry_max_age_s: float = 120.0,
        persist: bool = True,
        calibration_rounds: int = 1,
        reuse_baseline: bool = False,
        proximal_mu: float = 0.0,
        local_momentum: float = 0.9,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.health_cfg = HealthConfig(variant=variant, gamma=gamma, lam=lam, alpha=alpha,
                                       **(health_overrides or {}))
        self.db_url = db_url
        self.model_name = model_name
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.strategy_name = strategy_name
        self.telemetry_grace_s = telemetry_grace_s
        self.persist = persist
        self.last_round: List[Dict[str, Any]] = []  # para tests y diagnóstico
        # Step 3: no telemetry in the training window -> use the last known one if it
        # is newer than this (seconds). 0 disables the fallback.
        self.telemetry_max_age_s = max(0.0, float(telemetry_max_age_s))
        # v3: device baseline (capacity vs state), see fl_edge/aggregation/baseline.py
        #   calibration_rounds = N > 0: rounds 1..N use neutral weights and measure it
        #   calibration_rounds = 0 and reuse_baseline: load the last one from the DB
        self.calibration_rounds = max(0, int(calibration_rounds))
        self.reuse_baseline = reuse_baseline
        self.calibration = Calibration()
        self.baselines: Dict[str, Baseline] = {}
        self.hw_classes: Dict[str, str] = {}
        self._profiles_loaded = False
        # FedProx: weight of the proximal term the clients add to their local loss
        # (sent as "proximal-mu"; 0 = plain local SGD). Local momentum is also used by
        # FedNova to normalize the updates; the client trains with the same value.
        self.proximal_mu = max(0.0, float(proximal_mu))
        self.local_momentum = float(local_momentum)
        self._global_arrays = None  # global model sent in the current round
        # Step 5 (campaign): timings and participation of each round, for ROUND_FL and
        # MLflow (H5 overhead). Filled in aggregate_train, read by the ServerApp.
        self._t_sent: Dict[int, float] = {}
        self.round_info: Dict[int, Dict[str, Any]] = {}
        # Leave-one-out quality (step A3): the ServerApp sets a function
        # arrays -> (loss, accuracy) on its validation set. None = disabled.
        self.loo_fn = None
        # Campaign runs (A5): stop at the first failed node instead of going on with
        # fewer nodes (that run would not be comparable). Off in production.
        self.abort_on_failure = False

    @property
    def gamma(self) -> float:
        return self.health_cfg.gamma

    def summary(self) -> None:
        super().summary()
        c = self.health_cfg
        log(INFO, "\t├──> Telemetría: variante=%s γ=%s λ=%s α=%s pesos(c,f,m,θ)=(%s,%s,%s,%s)",
            c.variant, c.gamma, c.lam, c.alpha, c.w_cpu, c.w_freq, c.w_mem, c.w_temp)
        if self.calibration_rounds:
            log(INFO, "\t├──> Línea base: rondas de calibración 1..%s (pesos neutros, sin estrés)",
                self.calibration_rounds)
        else:
            log(INFO, "\t├──> Línea base: %s", "reutilizar la última guardada" if self.reuse_baseline
                else "sin calibración (fórmula absoluta)")
        missing = "neutral" if c.missing_hw_stress is None else f"penalización H={c.missing_hw_stress}"
        log(INFO, "\t├──> Telemetría faltante: último valor si tiene < %ss; si no, %s",
            int(self.telemetry_max_age_s), missing)

    # ------------------------------------------------------------------ helpers
    def _connect(self):
        try:
            import psycopg

            from fl_edge.registry.models import db_url_from_env

            return psycopg.connect(self.db_url or db_url_from_env(), connect_timeout=5)
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[telemetry] sin conexión a la BD (%s): componente de hardware neutral", exc)
            return None

    @staticmethod
    def _node_row(msg, weighted_by_key: str) -> Dict[str, Any]:
        content = msg.content
        metrics = next(iter(content.metric_records.values()))
        info = content.config_records.get(NODE_INFO_KEY) if hasattr(content, "config_records") else None
        device = str(info.get("device-id", "")) if info is not None else ""

        def num(key: str) -> Optional[float]:
            v = metrics.get(key)
            return float(v) if v is not None else None

        class_counts = info.get("class-counts") if info is not None else None
        return {
            "node_id": str(getattr(msg.metadata, "src_node_id", "") or ""),  # identificador opaco (texto)
            "device_label": device,
            "num_examples": float(metrics[weighted_by_key]),
            "steps_done": num("steps-done"),
            "steps_planned": num("steps-planned"),
            "t_start": num("train_started_unix"),
            "t_end": num("train_ended_unix"),
            "train_loss": num("train_loss"),
            "train_accuracy": num("train_accuracy"),
            # Step 5: what the client really used and its timings (older clients: None)
            "msg_received_unix": num("msg_received_unix"),
            "momentum_used": num("momentum-used"),
            "proximal_mu_used": num("proximal-mu-used"),
            "time_budget_s_used": num("time-budget-s-used"),
            "partition_id": num("partition-id"),
            "label_entropy": num("label-entropy"),
            "class_counts": str(class_counts) if class_counts else None,
        }

    def _attach_telemetry(self, rows: List[Dict[str, Any]], conn) -> None:
        """Telemetry of each node: its training window, else the last known values.

        telemetry_source: 'window' (normal), 'last' (fallback within telemetry_max_age_s)
        or 'none' (nothing: the formula applies the missing-telemetry policy).
        """
        from fl_edge.aggregation.telemetry import has_hw_signals, window_signals, workload_window

        for r in rows:
            r["telemetry_source"] = "none"
            if conn is None or not r["device_label"] or r["t_start"] is None or r["t_end"] is None:
                continue
            try:
                r.update(window_signals(conn, r["device_label"], r["t_start"], r["t_end"]))
                if has_hw_signals(r):
                    r["telemetry_source"] = "window"
                elif self.telemetry_max_age_s > 0:
                    # Nothing during training (agent stopped, data late...): the most recent
                    # values of the last telemetry_max_age_s seconds before the window ends.
                    last = window_signals(conn, r["device_label"],
                                          r["t_end"] - self.telemetry_max_age_s, r["t_end"])
                    if has_hw_signals(last):
                        last.pop("window_start", None)
                        last.pop("window_end", None)
                        r.update(last)
                        r["telemetry_source"] = "last"
            except Exception as exc:  # noqa: BLE001
                log(WARNING, "[telemetry] %s: no se pudo leer la ventana (%s)", r["device_label"], exc)
                conn.rollback()
            try:
                # Ground truth of the inference workload (A4): stored, never weighted
                r.update(workload_window(conn, r["device_label"], r["t_start"], r["t_end"]))
            except Exception as exc:  # noqa: BLE001
                log(WARNING, "[workload] %s: no se pudo leer la carga (%s)", r["device_label"], exc)
                conn.rollback()

    def _load_profiles(self, devices: List[str], conn) -> None:
        """Once per run: hardware class of each device and, if asked, saved baselines."""
        if self._profiles_loaded or conn is None:
            return
        self._profiles_loaded = True
        try:
            from fl_edge.aggregation.baseline import load_baselines, load_hw_classes

            self.hw_classes = load_hw_classes(conn, devices)
            if self.calibration_rounds == 0 and self.reuse_baseline:
                self.baselines = load_baselines(conn, self.model_name, devices)
                self._log_baselines("reutilizada de la BD")
        except Exception as exc:  # noqa: BLE001
            conn.rollback()
            log(WARNING, "[baseline] no se pudo leer perfiles/línea base (%s)", exc)

    def _finish_calibration(self, conn) -> None:
        self.baselines = self.calibration.baselines()
        self._log_baselines("calibrada en esta corrida")
        if self.persist and conn is not None and self.baselines:
            try:
                from fl_edge.aggregation.baseline import save_baselines

                save_baselines(conn, self.model_name, self.run_id, self.baselines)
                conn.commit()
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                log(WARNING, "[baseline] no se pudo guardar la línea base (%s)", exc)

    def _log_baselines(self, origin: str) -> None:
        def f(v, fmt="{:.1f}"):
            return "  -  " if v is None else fmt.format(v)

        log(INFO, "[baseline] línea base por dispositivo (%s):", origin)
        log(INFO, "[baseline]   %-10s %9s %6s %6s %6s  %-9s %s", "device", "pasos/s", "cpuPSI",
            "memPSI", "temp", "clase", "rango térmico")
        for device, b in sorted(self.baselines.items()):
            hw_class = self.hw_classes.get(device, "")
            t_range = thermal_range(hw_class) or self.health_cfg.temp_range
            log(INFO, "[baseline]   %-10s %9.2f %6s %6s %6s  %-9s %s-%s °C", device[:10],
                b.steps_per_sec, f(b.cpu_psi), f(b.mem_psi), f(b.temp_max, "{:.0f}"),
                hw_class or "(sin)", t_range[0], t_range[1])

    def _node_input(self, r: Dict[str, Any], use_baseline: bool) -> NodeInput:
        device = r["device_label"]
        b = self.baselines.get(device) if use_baseline else None
        duration = (r["t_end"] - r["t_start"]) if r["t_start"] is not None and r["t_end"] is not None else None
        r["has_baseline"] = b is not None
        return NodeInput(
            num_examples=r["num_examples"], steps_done=r["steps_done"],
            steps_planned=r["steps_planned"], cpu_psi=r.get("cpu_psi"),
            load_per_core=r.get("load_per_core"), mem_psi=r.get("mem_psi"),
            ram_pct=r.get("ram_pct"), freq_ratio=r.get("freq_ratio"), temp_max=r.get("temp_max"),
            train_seconds=duration,
            base_rate=b.steps_per_sec if b else None,
            base_cpu_psi=b.cpu_psi if b else None,
            base_mem_psi=b.mem_psi if b else None,
            temp_range=thermal_range(self.hw_classes.get(device)),
        )

    # ------------------------------------------------------------ configuración
    def configure_train(self, server_round, arrays, config, grid):
        """Keep the global model of the round (FedNova needs it) and add the
        local-training settings that every strategy of the family shares."""
        self._global_arrays = arrays
        self._t_sent[server_round] = time.time()
        config["server-round"] = int(server_round)   # client seeds its batch order with it
        config["local-momentum"] = self.local_momentum
        config["proximal-mu"] = self.proximal_mu
        return super().configure_train(server_round, arrays, config, grid)

    def _aggregate_arrays(self, contents, results, rows):
        """FedAvg: average of the local models weighted by omega_k (same function as
        Flower's FedAvg). FedNova overrides this method."""
        for content, h in zip(contents, results):
            next(iter(content.metric_records.values()))[WEIGHT_KEY] = float(h.weight)
        try:
            return aggregate_arrayrecords(contents, WEIGHT_KEY)
        finally:
            for content in contents:
                del next(iter(content.metric_records.values()))[WEIGHT_KEY]

    # --------------------------------------------------------------- agregación
    def aggregate_train(self, server_round: int, replies: Iterable[Any]):
        replies = list(replies)
        t_replies = time.time()
        valid_replies, error_replies = self._check_and_log_replies(replies, is_train=True)
        info: Dict[str, Any] = {
            "participants": len(valid_replies), "failures": len(error_replies),
            "train_phase_s": (t_replies - self._t_sent[server_round]) if server_round in self._t_sent else None,
            "telemetry_grace_s": self.telemetry_grace_s,
        }
        self.round_info[server_round] = info
        if self.abort_on_failure and error_replies:
            raise RunAborted(f"ronda {server_round}: {len(error_replies)} nodo(s) fallaron "
                             f"({len(valid_replies)} respondieron)")
        if not valid_replies:
            return None, None

        rows = [self._node_row(m, self.weighted_by_key) for m in valid_replies]

        # 1) Telemetría de cada ventana (la última muestra puede tardar unos segundos)
        conn = self._connect()
        if conn is not None and self.telemetry_grace_s > 0:
            time.sleep(self.telemetry_grace_s)
        t0 = time.perf_counter()
        self._attach_telemetry(rows, conn)
        info["telemetry_query_ms"] = (time.perf_counter() - t0) * 1000

        self._load_profiles([r["device_label"] for r in rows if r["device_label"]], conn)

        # 2) Salud y peso de cada nodo. In calibration rounds the weights are neutral
        #    (γ = 0, same as FedAvg) and the round feeds the device baseline.
        calibrating = server_round <= self.calibration_rounds
        cfg = replace(self.health_cfg, gamma=0.0) if calibrating else self.health_cfg
        t0 = time.perf_counter()
        results = compute_weights([self._node_input(r, not calibrating) for r in rows], cfg)
        info["health_ms"] = (time.perf_counter() - t0) * 1000
        info["calibration"] = calibrating
        for r, h in zip(rows, results):
            r.update(sig_work=h.work, sig_cpu=h.cpu, sig_freq=h.freq, sig_mem=h.mem,
                     sig_temp=h.temp, hw_stress=h.hw, stress=h.stress, health=h.health,
                     weight=h.weight, weight_share=h.weight_share, missing_hw=h.missing_hw,
                     expected_steps=h.expected_steps, calibration=calibrating)
        if calibrating:
            for r in rows:
                self.calibration.add(r)

        # 3) Agregación con los pesos ω_k: FedAvg (promedio ponderado) o FedNova
        #    (actualizaciones normalizadas por pasos), según la clase
        contents = [m.content for m in valid_replies]
        t0 = time.perf_counter()
        arrays = self._aggregate_arrays(contents, results, rows)
        info["aggregation_ms"] = (time.perf_counter() - t0) * 1000
        metrics = self.train_metrics_aggr_fn(contents, self.weighted_by_key)
        self._attach_quality(rows, contents, arrays)
        self._attach_loo(rows, contents, results, arrays, info)

        self._log_round(server_round, rows, calibrating)
        self.last_round = rows
        if calibrating and server_round == self.calibration_rounds:
            self._finish_calibration(conn)

        # 4) Registro (nunca bloquea el entrenamiento)
        if self.persist and conn is not None:
            try:
                from fl_edge.aggregation.persistence import insert_updates, upsert_round

                c = self.health_cfg
                round_id = upsert_round(conn, model_name=self.model_name, run_id=self.run_id,
                                        server_round=server_round, strategy=self.strategy_name,
                                        variant=c.variant, gamma=c.gamma, lam=c.lam, info=info)
                insert_updates(conn, round_id, rows)
                conn.commit()
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                log(WARNING, "[telemetry] no se pudo registrar la ronda %s (%s)", server_round, exc)
        if conn is not None:
            conn.close()
        return arrays, metrics

    def _attach_loo(self, rows, contents, results, new_arrays, info) -> None:
        """Leave-one-out: aggregate again without node k (same rule and weights for the
        rest) and evaluate on the server validation set.
            loo_delta_loss_k = loss(without k) - loss(all)   > 0: node k helped
            loo_delta_acc_k  = acc(all) - acc(without k)     > 0: node k helped
        Objective measure of each update's contribution, to correlate with its health."""
        if self.loo_fn is None or new_arrays is None or len(rows) < 2:
            return
        t0 = time.perf_counter()
        try:
            base_loss, base_acc = self.loo_fn(new_arrays)
            for k, r in enumerate(rows):
                keep = [i for i in range(len(rows)) if i != k]
                arrays_k = self._aggregate_arrays([contents[i] for i in keep], [results[i] for i in keep],
                                                  [rows[i] for i in keep])
                loss_k, acc_k = self.loo_fn(arrays_k)
                r["loo_delta_loss"] = float(loss_k - base_loss)
                r["loo_delta_acc"] = float(base_acc - acc_k)
            info["val_loss"], info["val_accuracy"] = float(base_loss), float(base_acc)
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[quality] leave-one-out no disponible en esta ronda (%s)", exc)
        info["loo_ms"] = (time.perf_counter() - t0) * 1000

    def _attach_quality(self, rows, contents, new_arrays) -> None:
        """Norm of each update and its cosine with the aggregated update (quality.py)."""
        if self._global_arrays is None or new_arrays is None:
            return
        try:
            from fl_edge.aggregation.quality import update_quality
            from fl_edge.records import arrayrecord_to_ndarrays

            global_w = arrayrecord_to_ndarrays(self._global_arrays)
            local_ws = [arrayrecord_to_ndarrays(next(iter(c.array_records.values()))) for c in contents]
            for r, (norm, cos) in zip(rows, update_quality(global_w, local_ws,
                                                           arrayrecord_to_ndarrays(new_arrays))):
                r["update_norm"], r["cosine_to_agg"] = norm, cos
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[quality] no se pudo medir la calidad de las actualizaciones (%s)", exc)

    def record_central(self, server_round: int, accuracy: float, loss: float,
                       extra: Optional[Dict[str, Any]] = None) -> None:
        """Lo llama el ServerApp tras evaluar el modelo global de la ronda.

        extra: central train metrics and timings of the round (see persistence)."""
        if not self.persist or server_round < 1:
            return
        conn = self._connect()
        if conn is None:
            return
        try:
            from fl_edge.aggregation.persistence import record_central

            record_central(conn, model_name=self.model_name, run_id=self.run_id,
                           server_round=server_round, accuracy=accuracy, loss=loss, extra=extra)
            conn.commit()
        except Exception as exc:  # noqa: BLE001
            log(WARNING, "[telemetry] no se pudo registrar la evaluación de la ronda %s (%s)", server_round, exc)
        finally:
            conn.close()

    @staticmethod
    def _log_round(server_round: int, rows: List[Dict[str, Any]], calibrating: bool = False) -> None:
        def f(v, fmt="{:.2f}"):
            return "  -  " if v is None else fmt.format(v)

        title = "calibración (pesos neutros)" if calibrating else "salud y peso por nodo"
        log(INFO, "[telemetry] ronda %s: %s", server_round, title)
        log(INFO, "[telemetry]   %-10s %5s %5s %6s %6s %6s %6s %6s | %5s %5s %6s", "device",
            "hechos", "esper", "trabajo", "cpuPSI", "frec", "memPSI", "temp", "s_k", "h_k", "peso")
        for r in rows:
            notes = []
            source = r.get("telemetry_source")
            if source == "last":
                notes.append("telemetría: último valor")
            elif r["missing_hw"]:
                notes.append("sin telemetría: penalización" if r.get("hw_stress") else "sin telemetría")
            if not calibrating and not r.get("has_baseline"):
                notes.append("sin línea base")
            if r.get("workload_peak_frac") is not None:   # ground truth, not used by h_k
                notes.append(f"carga {r.get('stress_profile')} "
                             f"{r.get('workload_target_pct') or 0:.0f}% (pico {100 * r['workload_peak_frac']:.0f}%)")
            log(INFO, "[telemetry]   %-10s %5s %5s %6s %6s %6s %6s %6s | %5s %5s %5.1f%%%s",
                (r["device_label"] or f"node{r['node_id']}")[:10],
                f(r.get("steps_done"), "{:.0f}"), f(r.get("expected_steps"), "{:.0f}"),
                f(1.0 - r["sig_work"]),
                f(r.get("cpu_psi"), "{:.1f}"), f(r.get("freq_ratio")), f(r.get("mem_psi"), "{:.1f}"),
                f(r.get("temp_max"), "{:.0f}"), f(r["stress"]), f(r["health"]),
                100 * r["weight_share"], f"  ({', '.join(notes)})" if notes else "")


class TelemetryWeightedFedNova(TelemetryWeightedFedAvg):
    """FedNova (Wang et al., NeurIPS 2020) with the same health weights.

    Only the averaging changes: each update is normalized by its local work before
    averaging (fl_edge/aggregation/fednova.py), so the nodes that train more steps do
    not pull the model towards their own objective. The weights p_k = omega_k / sum
    come from the health formula as in the FedAvg version:
        gamma = 0  -> plain FedNova (baseline)
        gamma > 0  -> FedNova + health (the contribution on top of FedNova)
    """

    def _aggregate_arrays(self, contents, results, rows):
        from fl_edge.aggregation.fednova import fednova_aggregate
        from fl_edge.records import arrayrecord_to_ndarrays, ndarrays_to_arrayrecord

        if self._global_arrays is None:  # pragma: no cover - configure_train always runs first
            raise RuntimeError("FedNova necesita el modelo global de la ronda")
        global_w = arrayrecord_to_ndarrays(self._global_arrays)
        local_w = [arrayrecord_to_ndarrays(next(iter(c.array_records.values()))) for c in contents]
        taus = [float(r.get("steps_done") or 0.0) for r in rows]
        omegas = [float(h.weight) for h in results]
        new_w = fednova_aggregate(global_w, local_w, omegas, taus, rho=self.local_momentum)
        return ndarrays_to_arrayrecord(new_w)
