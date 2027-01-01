"""Step A5: campaign runner (plan, run-config, resumable runs, retries)."""

from __future__ import annotations

import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from fl_edge import campaign

REPO_YAML = Path(__file__).resolve().parents[1] / "experiments" / "campaign.yaml"


def test_repo_campaign_plan():
    cfg = campaign.load(str(REPO_YAML))
    jobs = campaign.plan(cfg)
    # main 5x6 + ablation 2x6 + agnostic 2x3; the manual dose block is not planned
    assert len(jobs) == 30 + 12 + 6
    assert {j.block for j in jobs} == {"main", "ablation", "agnostic"}
    assert jobs == campaign.plan(cfg)                         # deterministic
    seeds = [j.seed for j in jobs]
    assert seeds == sorted(seeds)                             # interleaved by seed
    first = [j.strategy for j in jobs if j.block == "main" and j.seed == 1]
    second = [j.strategy for j in jobs if j.block == "main" and j.seed == 2]
    assert sorted(first) == sorted(second) and first != second   # shuffled per seed
    rc = jobs[0].run_config
    assert rc["expected-devices"] == "NODE001,NODE003,VPNNODE001"
    assert rc["min-train-nodes"] == 3 and rc["abort-on-failure"] is True
    assert rc["num-server-rounds"] == 20 and rc["campaign"] == "tesis-v1"
    agn = next(j for j in jobs if j.block == "agnostic")
    assert agn.run_config["dataset"] == "fashion_mnist" and agn.run_config["local-epochs"] == 1


def test_manual_block_only_on_request():
    cfg = campaign.load(str(REPO_YAML))
    dose = campaign.plan(cfg, "dose")
    assert len(dose) == 1 and dose[0].run_config["num-server-rounds"] == 16
    with pytest.raises(ValueError):
        campaign.plan(cfg, "nope")


def test_run_config_arg():
    arg = campaign.run_config_arg({"dataset": "har", "seed": 3, "gamma": 1.0, "abort-on-failure": True})
    assert arg == "dataset='har' seed=3 gamma=1.0 abort-on-failure=true"


@pytest.mark.skipif(not os.getenv("PG_TEST_URL"), reason="needs PG_TEST_URL")
def test_runner_retries_invalid_and_resumes(tmp_path, monkeypatch):
    import psycopg

    url = os.environ["PG_TEST_URL"]
    name = "pytest-campaign"
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("DELETE FROM RUN_FL WHERE CAMPAIGN = %s", (name,))
    yaml_path = tmp_path / "c.yaml"
    yaml_path.write_text(textwrap.dedent(f"""
        name: {name}
        devices: [NODE001]
        run_config: {{dataset: har}}
        runner: {{cooldown_s: 0, max_attempts: 3, run_timeout_s: 60}}
        blocks:
          - {{name: main, strategies: [fedavg, telemetry_weighted], seeds: [1]}}
    """))
    # Fake "flwr run": writes the RUN_FL row the ServerApp would write. The first
    # attempt of telemetry_weighted ends invalid (a node failed), the next completes.
    fake = tmp_path / "flwr"
    fake.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import re, sys, time, uuid, psycopg
        rc = dict(re.findall(r"([\\w-]+)='?([^' ]+)'?", sys.argv[-1]))
        flag = "{tmp_path}/" + rc["strategy"]
        import os
        status = "invalid" if rc["strategy"] == "telemetry_weighted" and not os.path.exists(flag) else "completed"
        open(flag, "w").close()
        with psycopg.connect("{url}", autocommit=True) as c:
            c.execute("INSERT INTO RUN_FL (RUN_ID, CAMPAIGN, BLOCK, STRATEGY, SEED, STATUS, DURATION_S) "
                      "VALUES (%s, %s, %s, %s, %s, %s, 60)",
                      (uuid.uuid4().hex, rc["campaign"], rc["block"], rc["strategy"], int(rc["seed"]), status))
        print("Successfully started run 1")
    """))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FEDSBC_FLWR_BIN", str(fake))
    monkeypatch.setattr(campaign, "_connect", lambda: psycopg.connect(url, autocommit=True))
    monkeypatch.setattr(campaign, "stale_devices", lambda conn, devices: [])
    monkeypatch.setattr(campaign, "ROOT", tmp_path)

    cfg = campaign.load(str(yaml_path))
    assert campaign.Runner(cfg, str(yaml_path)).run() == 0
    runner = campaign.Runner(cfg, str(yaml_path))
    assert runner.attempts() == {"main/fedavg/s1": 1, "main/telemetry_weighted/s1": 2}
    rows = campaign.status_rows(cfg)
    assert rows[0]["completed"] == 2 and rows[0]["invalid"] == 1
    # Resumable: a second pass launches nothing
    assert campaign.Runner(cfg, str(yaml_path)).run() == 0
    assert campaign.Runner(cfg, str(yaml_path)).attempts()["main/fedavg/s1"] == 1
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("DELETE FROM RUN_FL WHERE CAMPAIGN = %s", (name,))


def test_suspended_host_invalidates_the_run(tmp_path, monkeypatch):
    """The Docker VM sleeps with the host: a long gap between checks stops the run and
    marks it invalid (its round times include the sleep)."""
    from datetime import datetime

    fake = tmp_path / "flwr"
    fake.write_text(f"#!{sys.executable}\nimport sys, time\nif 'stop' in sys.argv: sys.exit(0)\nprint('Successfully started run 7', flush=True)\ntime.sleep(30)\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FEDSBC_FLWR_BIN", str(fake))
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.setattr(campaign, "POLL_S", 0.2)
    clock = {"t": 1000.0, "calls": 0}

    def fake_time():                       # jumps 1 h at the 3rd check
        clock["calls"] += 1
        clock["t"] += 0.2 + (3600 if clock["calls"] == 4 else 0)
        return clock["t"]

    monkeypatch.setattr(campaign.time, "time", fake_time)
    row = {"RUN_ID": "r1", "STATUS": "completed", "NOTES": None, "STARTED_AT_UTC": datetime(2100, 1, 1),
           "DURATION_S": 1, "FINAL_ACCURACY": 0.8}
    monkeypatch.setattr(campaign, "runs_of", lambda conn, name, job: [row])
    executed = []
    conn = type("C", (), {"execute": lambda self, q, p=None: executed.append((q, p))})()
    cfg = {"name": "t", "devices": ["NODE001"], "blocks": [], "runner": {"run_timeout_s": 7200}}
    status = campaign.Runner(cfg, "x").run_job(conn, campaign.Job("main", "fedavg", 1, {}), 1)
    assert status == "invalid"
    assert executed and "servidor suspendido" in executed[0][1][0]


def test_suspension_does_not_use_an_attempt(tmp_path, monkeypatch):
    """A run lost to a host suspension is given back: the job can still be tried."""
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    cfg = {"name": "t", "devices": ["NODE001"], "blocks": [], "runner": {"max_attempts": 3}}
    runner = campaign.Runner(cfg, "x")
    job = campaign.Job("main", "fedavg", 1, {})
    for _ in range(3):
        runner.add_attempt(job)
    runs = [{"STATUS": "invalid", "NOTES": "campaign: servidor suspendido ~331 min durante la corrida"},
            {"STATUS": "invalid", "NOTES": "nodo VPNNODE001 falló"},
            {"STATUS": "invalid", "NOTES": "campaign: servidor suspendido ~2 min durante la corrida"}]
    monkeypatch.setattr(campaign, "runs_of", lambda conn, name, j: runs)
    assert runner.tries(None, job) == (1, 2)
    assert runner.can_try(None, job)
    # but not forever
    runs += [{"STATUS": "invalid", "NOTES": "campaign: servidor suspendido ~5 min"}] * 3
    assert not runner.can_try(None, job)


def test_keep_awake_follows_the_campaign(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("keep_awake", Path(__file__).parents[1] / "scripts" / "keep_awake.py")
    ka = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ka)
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "campaign.yaml").write_text("name: demo-1\ndevices: []\n")
    assert ka.campaign_name(tmp_path / "experiments" / "campaign.yaml") == "demo-1"
    folder = tmp_path / "results" / "demo-1"
    folder.mkdir(parents=True)
    pid = folder / "runner.pid"
    pid.write_text("1")
    monkeypatch.setattr(ka, "ROOT", tmp_path)
    monkeypatch.setattr(ka, "CHECK_S", 0.05)
    monkeypatch.setattr(ka, "GONE_GRACE_S", 0.1)
    held = []
    monkeypatch.setattr(ka.Awake, "hold", lambda self: held.append(1) or (pid.unlink() if len(held) == 3 else None))
    monkeypatch.setattr(ka.Awake, "release", lambda self: held.append("released"))
    assert ka.main([]) == 0
    assert held[-1] == "released" and held.count(1) >= 3


def test_session_and_cut_runs(tmp_path, monkeypatch):
    """--hours does not launch a run that does not fit, and a run left "running" by a
    shutdown is closed as invalid without using an attempt."""
    import psycopg

    url = os.environ.get("PG_TEST_URL")
    if not url:
        pytest.skip("PG_TEST_URL not set")
    name = "pytest-session"
    yaml_path = tmp_path / "c.yaml"
    yaml_path.write_text(textwrap.dedent(f"""
        name: {name}
        devices: [NODE001]
        run_config: {{dataset: har}}
        runner: {{cooldown_s: 0, max_attempts: 3}}
        blocks:
          - {{name: main, strategies: [fedavg], seeds: [1]}}
    """))
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("DELETE FROM RUN_FL WHERE CAMPAIGN = %s", (name,))
        c.execute("INSERT INTO RUN_FL (RUN_ID, CAMPAIGN, BLOCK, STRATEGY, SEED, STATUS) "
                  "VALUES ('cut1', %s, 'main', 'fedavg', 1, 'running')", (name,))
    monkeypatch.setenv("FEDSBC_FLWR_BIN", "/bin/false")          # must not be launched
    monkeypatch.setattr(campaign, "_connect", lambda: psycopg.connect(url, autocommit=True))
    monkeypatch.setattr(campaign, "stale_devices", lambda conn, devices: [])
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    cfg = campaign.load(str(yaml_path))
    runner = campaign.Runner(cfg, str(yaml_path))
    runner.add_attempt(campaign.Job("main", "fedavg", 1))         # the cut run had used one
    assert runner.run(hours=0.1) == 0                              # 6 min < 40 min: no launch
    log = (tmp_path / "results" / name / "campaign.log").read_text()
    assert "fin de la sesión" in log and "cortada por un apagado" in log
    with psycopg.connect(url, autocommit=True) as c:
        status = c.execute("SELECT STATUS FROM RUN_FL WHERE RUN_ID = 'cut1'").fetchone()[0]
        c.execute("DELETE FROM RUN_FL WHERE CAMPAIGN = %s", (name,))
    assert status == "invalid"
    assert not (tmp_path / "results" / name / "runner.pid").exists()


def test_stale_pid_of_another_program_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    runner = campaign.Runner({"name": "t", "devices": [], "blocks": []}, "x")
    runner.pid_file.write_text(str(os.getpid()))                   # alive, but it is pytest
    runner.lock()
    assert runner.pid_file.read_text() == str(os.getpid())
