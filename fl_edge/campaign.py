"""Campaign runner (step A5): runs every run of experiments/campaign.yaml, unattended.

    uv run python -m fl_edge.campaign plan   experiments/campaign.yaml   # order, no run
    uv run python -m fl_edge.campaign run    experiments/campaign.yaml   # run (resumable)
    uv run python -m fl_edge.campaign run    experiments/campaign.yaml --block dose
    uv run python -m fl_edge.campaign status experiments/campaign.yaml
    uv run python -m fl_edge.campaign stop   experiments/campaign.yaml   # after the current run

Run it inside the SuperLink container with `docker compose ... exec -d` so it does
not depend on an open terminal; everything goes to results/<campaign>/campaign.log.

Design:
- Order: by seed; inside a seed, every block and its strategies in a seeded random
  order. Time of day and accumulated heat do not line up with one strategy.
- Resumable: a combination (block, strategy, seed) that has a completed run in
  RUN_FL is skipped. Attempts are counted in results/<campaign>/attempts.json.
- Paired comparison: every run asks for exactly the campaign devices
  (expected-devices) and stops at the first failed node (abort-on-failure). Such a
  run ends as "invalid" and is tried again, up to runner.max_attempts.
- A host suspension (laptop asleep) also makes the run invalid, but it is a problem
  of the server, not of the strategy: it does not use one of the max_attempts (it is
  repeated up to MAX_SUSPENDED times). Run scripts/keep_awake.py on the host.
- Sessions (a server that is not always on): `run --hours 5` launches runs only
  while one more run still fits in the session, then stops cleanly. A run cut by a
  shutdown stays "running" in RUN_FL; the next start closes it as invalid (it does not
  use an attempt either).
- Before each run it waits until every device sends telemetry (agent alive), and
  rests runner.cooldown_s after each run (test devices have no fan).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]          # project root (pyproject.toml)
FEDERATION = "edge-sbc"
TELEMETRY_FRESH_S = 90                                # agent alive = telemetry this recent
POLL_S = 10                                           # check the running run every 10 s
SUSPEND_GAP_S = 120                                   # a longer gap between checks = host suspended
SUSPEND_NOTE = "servidor suspendido"                  # NOTES mark of such runs (RUN_FL)
MAX_SUSPENDED = 5                                     # repeats of one run after suspensions
DEFAULT_RUN_S = 40 * 60                               # run length guess before any run ends


@dataclass
class Job:
    block: str
    strategy: str
    seed: int
    run_config: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.block}/{self.strategy}/s{self.seed}"


# ------------------------------------------------------------------------ plan

def load(path: str) -> Dict[str, Any]:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in ("name", "devices", "blocks"):
        if not cfg.get(k):
            raise ValueError(f"{path}: falta '{k}'")
    return cfg


def plan(cfg: Dict[str, Any], only_block: Optional[str] = None) -> List[Job]:
    blocks = [b for b in cfg["blocks"]
              if (b["name"] == only_block if only_block else not b.get("manual"))]
    if only_block and not blocks:
        raise ValueError(f"no existe el bloque '{only_block}'")
    devices = list(cfg["devices"])
    jobs: List[Job] = []
    for seed in sorted({s for b in blocks for s in b["seeds"]}):
        for b in blocks:
            if seed not in b["seeds"]:
                continue
            strategies = list(b["strategies"])
            random.Random(f"{cfg['name']}:{b['name']}:{seed}").shuffle(strategies)
            for strategy in strategies:
                rc = {**cfg.get("run_config", {}), **b.get("run_config", {})}
                rc.update({"strategy": strategy, "seed": seed, "campaign": cfg["name"],
                           "block": b["name"], "expected-devices": ",".join(devices),
                           "min-train-nodes": len(devices), "abort-on-failure": True})
                jobs.append(Job(b["name"], strategy, seed, rc))
    return jobs


def run_config_arg(rc: Dict[str, Any]) -> str:
    """Flower --run-config string: key=value, strings in single quotes."""
    parts = []
    for k, v in rc.items():
        if isinstance(v, bool):
            parts.append(f"{k}={'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}='{v}'")
    return " ".join(parts)


# -------------------------------------------------------------------- database

def _connect():
    import psycopg

    from fl_edge.registry.models import db_url_from_env

    return psycopg.connect(db_url_from_env(), connect_timeout=5, autocommit=True)


def runs_of(conn, campaign: str, job: Job) -> List[Dict[str, Any]]:
    cur = conn.execute(
        """SELECT RUN_ID, STATUS, NOTES, STARTED_AT_UTC, DURATION_S, FINAL_ACCURACY
           FROM RUN_FL WHERE CAMPAIGN = %s AND BLOCK = %s AND STRATEGY = %s AND SEED = %s
           ORDER BY STARTED_AT_UTC""", (campaign, job.block, job.strategy, job.seed))
    cols = [d.name.upper() for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def stale_devices(conn, devices: List[str]) -> List[str]:
    """Devices whose agent sent no telemetry in the last TELEMETRY_FRESH_S seconds."""
    cur = conn.execute(
        """SELECT ID_DEVICE FROM PRESSURE_STALL WHERE ID_DEVICE = ANY(%s)
           AND COLLECTED_AT_UTC > (NOW() AT TIME ZONE 'UTC') - make_interval(secs => %s)
           GROUP BY ID_DEVICE""", (devices, TELEMETRY_FRESH_S))
    fresh = {r[0] for r in cur.fetchall()}
    return [d for d in devices if d not in fresh]


# ---------------------------------------------------------------------- runner

class Runner:
    def __init__(self, cfg: Dict[str, Any], config_path: str):
        self.cfg = cfg
        self.name = cfg["name"]
        self.devices = list(cfg["devices"])
        r = cfg.get("runner", {})
        self.cooldown_s = float(r.get("cooldown_s", 300))
        self.max_attempts = int(r.get("max_attempts", 3))
        self.run_timeout_s = float(r.get("run_timeout_s", 7200))
        self.dir = ROOT / "results" / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        self.attempts_file = self.dir / "attempts.json"
        self.stop_file = self.dir / "STOP"
        self.pid_file = self.dir / "runner.pid"
        self.config_path = config_path

    # ---- small helpers
    def log(self, msg: str) -> None:
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [campaign] {msg}"
        print(line, flush=True)
        with open(self.dir / "campaign.log", "a") as f:
            f.write(line + "\n")

    def attempts(self) -> Dict[str, int]:
        try:
            return json.loads(self.attempts_file.read_text())
        except (OSError, ValueError):
            return {}

    def add_attempt(self, job: Job) -> int:
        a = self.attempts()
        a[job.key] = a.get(job.key, 0) + 1
        self.attempts_file.write_text(json.dumps(a, indent=2))
        return a[job.key]

    def tries(self, conn, job: Job) -> tuple:
        """(attempts that count, runs lost to a host suspension). The suspended runs
        are read from RUN_FL, so earlier ones are also given back."""
        suspended = sum(SUSPEND_NOTE in (r.get("NOTES") or "") for r in runs_of(conn, self.name, job))
        return max(self.attempts().get(job.key, 0) - suspended, 0), suspended

    def can_try(self, conn, job: Job) -> bool:
        used, suspended = self.tries(conn, job)
        return used < self.max_attempts and suspended < MAX_SUSPENDED

    def lock(self) -> None:
        if self.pid_file.exists():
            try:
                pid = int(self.pid_file.read_text())
                os.kill(pid, 0)
                # After a restart of the container the pid can belong to another program
                cmdline = Path(f"/proc/{pid}/cmdline")
                if cmdline.exists() and b"fl_edge.campaign" not in cmdline.read_bytes():
                    raise ProcessLookupError
                raise SystemExit(f"ya hay un programa de campaña en curso (pid {pid}); "
                                 f"si no es así, borra {self.pid_file}")
            except (ValueError, ProcessLookupError, PermissionError):
                pass
        self.pid_file.write_text(str(os.getpid()))

    def flwr(self) -> str:
        if os.getenv("FEDSBC_FLWR_BIN"):          # tests
            return os.environ["FEDSBC_FLWR_BIN"]
        cand = Path(sys.executable).parent / "flwr"
        return str(cand) if cand.exists() else "flwr"

    # ---- one run
    def wait_devices(self, conn) -> None:
        waited = 0
        while True:
            missing = stale_devices(conn, self.devices)
            if not missing:
                return
            if waited % 600 == 0:
                self.log(f"esperando telemetría de {missing} antes de lanzar la corrida")
            if self.stop_file.exists():
                return
            time.sleep(60)
            waited += 60

    def run_job(self, conn, job: Job, attempt: int) -> str:
        launched = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=5)
        log_path = self.dir / "logs" / f"{job.block}-{job.strategy}-s{job.seed}-try{attempt}.log"
        cmd = [self.flwr(), "run", ".", FEDERATION, "--stream", "--run-config", run_config_arg(job.run_config)]
        counted, suspended = self.tries(conn, job)      # already includes this try
        extra = f", +{suspended} repetida(s) por suspensión" if suspended else ""
        self.log(f"▶ {job.key} (intento {counted}/{self.max_attempts}{extra}) | "
                 f"log {log_path.relative_to(ROOT)}")
        t0 = time.time()
        problem = ""
        with open(log_path, "w") as out:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, text=True)
            # Wall-clock loop (not proc.wait): if the host sleeps, the monotonic clock of
            # the Docker VM stops too and a timeout would never fire. A suspension also
            # ruins the run (nodes drop, round times include the sleep): stop it.
            last = time.time()
            while proc.poll() is None:
                time.sleep(POLL_S)
                now = time.time()
                if now - last > SUSPEND_GAP_S:
                    problem = (f"{SUSPEND_NOTE} ~{(now - last) / 60:.0f} min durante la corrida "
                               f"(tiempos inválidos; no cuenta como intento)")
                elif now - t0 > self.run_timeout_s:
                    problem = f"más de {self.run_timeout_s:.0f} s"
                last = now
                if problem:
                    self.log(f"  {job.key}: {problem}; se detiene")
                    flower_id = re.search(r"Successfully started run (\d+)", log_path.read_text())
                    if flower_id:
                        try:
                            subprocess.run([self.flwr(), "stop", flower_id.group(1), ".", FEDERATION],
                                           cwd=ROOT, capture_output=True, timeout=60)
                        except subprocess.TimeoutExpired:
                            pass
                    proc.kill()
                    break
        # Result from RUN_FL (the ServerApp writes it), not from the CLI exit code
        rows = [r for r in runs_of(conn, self.name, job) if r["STARTED_AT_UTC"] >= launched]
        if not rows:
            tail = log_path.read_text()[-600:].strip().replace("\n", " | ")
            self.log(f"  {job.key}: la corrida no llegó a registrarse ({time.time() - t0:.0f} s). "
                     f"Final del log: {tail[-300:]}")
            return "no-run"
        r = rows[-1]
        if problem and r["STATUS"] != "invalid":
            # Not comparable (suspension or timeout): repeat it
            conn.execute("UPDATE RUN_FL SET STATUS = 'invalid', NOTES = %s WHERE RUN_ID = %s",
                         (f"campaign: {problem}", r["RUN_ID"]))
            r["STATUS"], r["NOTES"] = "invalid", f"campaign: {problem}"
        if r["STATUS"] == "running":   # ServerApp died without closing its run
            conn.execute("UPDATE RUN_FL SET STATUS = 'failed', NOTES = %s WHERE RUN_ID = %s",
                         ("campaign: el ServerApp terminó sin cerrar la corrida", r["RUN_ID"]))
            r["STATUS"] = "failed"
        acc = f" | precisión final {r['FINAL_ACCURACY']:.4f}" if r.get("FINAL_ACCURACY") is not None else ""
        self.log(f"  {job.key}: {r['STATUS']} en {time.time() - t0:.0f} s ({r['RUN_ID']}){acc}"
                 + (f" | {r['NOTES']}" if r.get("NOTES") and r["STATUS"] != "completed" else ""))
        return r["STATUS"]

    def close_cut_runs(self, conn) -> None:
        """Runs left "running" by a shutdown of the server (no runner can be running them:
        we hold the lock). Closed as invalid with the suspension mark."""
        cur = conn.execute(
            """UPDATE RUN_FL SET STATUS = 'invalid', NOTES = %s
               WHERE CAMPAIGN = %s AND STATUS = 'running' RETURNING BLOCK, STRATEGY, SEED""",
            (f"campaign: {SUSPEND_NOTE} o apagado antes de terminar la corrida (no cuenta como intento)",
             self.name))
        for b, st, seed in cur.fetchall():
            self.log(f"  {b}/{st}/s{seed}: quedó cortada por un apagado del servidor; se marca invalid")

    def run_length_s(self, conn) -> float:
        cur = conn.execute("SELECT AVG(DURATION_S) FROM RUN_FL WHERE CAMPAIGN = %s AND STATUS = 'completed'",
                           (self.name,))
        mean = cur.fetchone()[0]
        return float(mean) if mean else DEFAULT_RUN_S

    # ---- whole campaign
    def run(self, only_block: Optional[str] = None, hours: Optional[float] = None) -> int:
        self.lock()
        try:
            if self.stop_file.exists():
                self.stop_file.unlink()
            jobs = plan(self.cfg, only_block)
            planned = len(jobs)
            deadline = time.time() + hours * 3600 if hours else None
            self.log(f"campaña '{self.name}' ({self.config_path}): {len(jobs)} corridas planificadas"
                     + (f", bloque {only_block}" if only_block else "")
                     + (f", sesión de {hours:g} h" if hours else ""))
            with _connect() as conn:
                self.close_cut_runs(conn)
                for i, job in enumerate(jobs, 1):
                    if self.stop_file.exists():
                        self.log("detenida a pedido (STOP)")
                        return 0
                    if any(r["STATUS"] == "completed" for r in runs_of(conn, self.name, job)):
                        continue
                    if not self.can_try(conn, job):
                        continue
                    if deadline is not None:
                        need = self.run_length_s(conn) * 1.15      # margin for a slow run
                        if time.time() + need > deadline:
                            self.log(f"fin de la sesión: otra corrida (~{need / 60:.0f} min) no termina "
                                     f"antes del límite; se retoma con el próximo 'run'")
                            self.log("campaña en pausa: " + summary_line(self.cfg))
                            return 0
                    self.wait_devices(conn)
                    if self.stop_file.exists():
                        continue
                    attempt = self.add_attempt(job)      # raw count: unique log file per try
                    self.log(f"[{i}/{len(jobs)}]" + (" (repetición)" if i > planned else ""))
                    status = self.run_job(conn, job, attempt)
                    if status != "completed" and self.can_try(conn, job):
                        # Try it again later in this pass (after the cooldown)
                        jobs.append(job)
                    if deadline is not None and time.time() + self.run_length_s(conn) * 1.15 > deadline:
                        continue            # no rest: the session ends at the next check
                    self.log(f"  descanso {self.cooldown_s:.0f} s")
                    time.sleep(self.cooldown_s)
            self.log("campaña terminada: " + summary_line(self.cfg))
            return 0
        finally:
            self.pid_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------- status

def summary_line(cfg: Dict[str, Any]) -> str:
    try:
        rows = status_rows(cfg)
    except Exception as exc:  # noqa: BLE001
        return f"(sin base de datos: {exc})"
    done = sum(r["completed"] for r in rows)
    total = sum(r["total"] for r in rows)
    return f"{done}/{total} combinaciones completas"


def status_rows(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    runner = Runner(cfg, "")
    attempts = runner.attempts()
    with _connect() as conn:
        for b in cfg["blocks"]:
            jobs = plan(cfg, b["name"])
            row = {"block": b["name"], "manual": bool(b.get("manual")), "total": len(jobs),
                   "completed": 0, "invalid": 0, "suspended": 0, "failed": 0, "exhausted": 0,
                   "durations": []}
            for job in jobs:
                runs = runs_of(conn, cfg["name"], job)
                ok = [r for r in runs if r["STATUS"] == "completed"]
                row["completed"] += bool(ok)
                row["invalid"] += sum(r["STATUS"] == "invalid" for r in runs)
                row["failed"] += sum(r["STATUS"] == "failed" for r in runs)
                row["durations"] += [r["DURATION_S"] for r in ok if r["DURATION_S"]]
                suspended = sum(SUSPEND_NOTE in (r.get("NOTES") or "") for r in runs)
                row["suspended"] += suspended
                used = max(attempts.get(job.key, 0) - suspended, 0)
                if not ok and (used >= runner.max_attempts or suspended >= MAX_SUSPENDED):
                    row["exhausted"] += 1
            out.append(row)
    return out


def print_status(cfg: Dict[str, Any]) -> None:
    rows = status_rows(cfg)
    runner = Runner(cfg, "")
    print(f"Campaña {cfg['name']} | equipos {', '.join(cfg['devices'])}")
    print(f"{'bloque':<10} {'hechas':>7} {'total':>6} {'inválidas':>10} {'(suspens.)':>10} {'fallidas':>9} {'agotadas':>9}  duración media")
    durations, pending = [], 0
    for r in rows:
        d = r["durations"]
        durations += d
        if not r["manual"]:
            pending += r["total"] - r["completed"] - r["exhausted"]
        mean = f"{sum(d) / len(d) / 60:.0f} min" if d else "-"
        print(f"{r['block']:<10} {r['completed']:>7} {r['total']:>6} {r['invalid']:>10} {r['suspended']:>10} {r['failed']:>9} "
              f"{r['exhausted']:>9}  {mean}{'  (manual)' if r['manual'] else ''}")
    if pending:
        per_run = (sum(durations) / len(durations) if durations else 50 * 60) + runner.cooldown_s
        print(f"Pendientes (sin bloques manuales): {pending} | estimado {pending * per_run / 3600:.1f} h")
    running = "en curso" if runner.pid_file.exists() else "detenido"
    print(f"Programa: {running} | log: {(runner.dir / 'campaign.log').relative_to(ROOT)}")


# ------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Programa de la campaña experimental")
    p.add_argument("command", choices=["plan", "run", "status", "stop"])
    p.add_argument("config", help="experiments/campaign.yaml")
    p.add_argument("--block", help="solo este bloque (necesario para los bloques manuales)")
    p.add_argument("--hours", type=float,
                   help="run: duración de la sesión; no lanza una corrida que no termine antes")
    args = p.parse_args(argv)

    cfg = load(args.config)
    if args.command == "plan":
        jobs = plan(cfg, args.block)
        for i, j in enumerate(jobs, 1):
            print(f"{i:>3}. {j.key:<32} {run_config_arg(j.run_config)}")
        print(f"{len(jobs)} corridas")
        return 0
    if args.command == "status":
        print_status(cfg)
        return 0
    if args.command == "stop":
        runner = Runner(cfg, args.config)
        runner.stop_file.write_text("stop\n")
        print("Se detendrá al terminar la corrida actual.")
        return 0
    return Runner(cfg, args.config).run(args.block, args.hours)


if __name__ == "__main__":
    sys.exit(main())
